"""S1: INT8 post-training quantization of the BN-folded CNN, integer-only and bit-exact.

Scheme (identical to what the HLS kernels must compute):
  * Activations: int8, symmetric, one scale per tensor.
      - network input: signed int8 in [-127, 127]
      - after ReLU:    int8 in [0, 127]
  * Weights: int8 symmetric in [-127, 127], one scale per output channel for convs,
    one scale for the whole FC layer (so the int32 logits are directly comparable).
  * Bias: int32, scale = s_in * s_w[c].
  * Conv/FC accumulator: int32  acc = sum(wq * xq) + bq
  * Requantize + ReLU (integer only):
        y = clamp((acc * m0[c] + 2^(sh[c]-1)) >> sh[c], 0, 127)
    where m0[c] * 2^-sh[c] ~= s_in * s_w[c] / s_out, and m0 is a 16-bit integer in [2^14, 2^15).
    (>> is an arithmetic shift, i.e. floor division; adding 2^(sh-1) first gives round-half-up.)
  * 2x2 max pool on the int8 values (requant is monotonic, so pool order does not matter).
  * FC output: int32 logits, no requant; prediction = argmax.

The integer pipeline is evaluated in float64 on the GPU. Every intermediate value is an
integer below 2^53, so float64 arithmetic is exact and the results match C++ bit for bit.

Outputs:
  model/cnn_int8.pt   dict: per layer wq (int8), bq (int32), m0 (int32), sh (int32), plus scales
  prints FP32 vs INT8 test accuracy
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from train import DEFAULT_DATA, HERE, evaluate, folded_forward, load_cifar

QMAX = 127
M0_BITS = 15  # m0 in [2^14, 2^15): fits a signed 16-bit multiplier operand
LAYERS = ["conv1", "conv2", "conv3"]


# ---------------------------------------------------------------- calibration
@torch.no_grad()
def activation_ranges(w, x, pct):
    """Return the calibration range of the network input and of each conv output (after ReLU)."""
    acts = {"input": [], "conv1": [], "conv2": [], "conv3": []}
    for i in range(0, x.shape[0], 1000):
        h = x[i:i + 1000]
        acts["input"].append(h.abs().flatten())
        for k, name in enumerate(LAYERS, start=1):
            h = F.relu(F.conv2d(h, w[f"{name}.weight"], w[f"{name}.bias"], padding=1))
            acts[name].append(h.flatten())
            h = F.max_pool2d(h, 2)
    out = {}
    for k, v in acts.items():
        v = torch.cat(v)
        if pct >= 100:
            out[k] = v.max().item()
        else:
            # torch.quantile has an input-size limit; subsample deterministically
            v = v[torch.randperm(v.numel(), generator=torch.Generator(device=v.device).manual_seed(0),
                                 device=v.device)[:4_000_000]]
            out[k] = torch.quantile(v, pct / 100).item()
    return out


def fixed_point_multiplier(m):
    """Write positive real m as m0 * 2^-sh with m0 an integer in [2^(M0_BITS-1), 2^M0_BITS)."""
    m0 = torch.zeros_like(m, dtype=torch.int64)
    sh = torch.zeros_like(m, dtype=torch.int64)
    for i, v in enumerate(m.tolist()):
        s = 0
        while v * 2 ** s < 2 ** (M0_BITS - 1):
            s += 1
        q = round(v * 2 ** s)
        if q >= 2 ** M0_BITS:  # rounding overflow
            s -= 1
            q = round(v * 2 ** s)
        m0[i], sh[i] = q, s
    return m0, sh


# ---------------------------------------------------------------- quantization
def quantize(w, ranges):
    q = {"s_input": ranges["input"] / QMAX}
    s_in = q["s_input"]
    for name in LAYERS + ["fc"]:
        W, b = w[f"{name}.weight"].double(), w[f"{name}.bias"].double()
        s_w = W.flatten(1).abs().max(1).values.clamp_min(1e-12) / QMAX
        if name == "fc":
            # One scale for the whole FC layer: the int32 logits then share a common scale and
            # argmax can be taken directly on them (per-row scales would make them incomparable).
            s_w = torch.full_like(s_w, s_w.max().item())
        shape = (-1,) + (1,) * (W.dim() - 1)
        wq = torch.clamp(torch.round(W / s_w.view(shape)), -QMAX, QMAX).to(torch.int8)
        bq = torch.round(b / (s_in * s_w)).to(torch.int32)
        layer = {"wq": wq, "bq": bq, "s_w": s_w.float(), "s_in": s_in}
        if name != "fc":
            s_out = ranges[name] / QMAX
            m0, sh = fixed_point_multiplier(s_in * s_w / s_out)
            layer.update(m0=m0.to(torch.int32), sh=sh.to(torch.int32), s_out=s_out)
            s_in = s_out
        q[name] = layer
    return q


def quantize_input(x, s_input):
    """Float normalized image -> int8. Done once in Python; the testbench reads the result."""
    return torch.clamp(torch.round(x / s_input), -QMAX, QMAX).to(torch.int8)


@torch.no_grad()
def int_forward(q, xq):
    """Bit-exact integer inference. xq: int8 tensor N,3,32,32. Returns int64 logits N,10."""
    h = xq.double()
    for name in LAYERS:
        L = q[name]
        acc = F.conv2d(h, L["wq"].double().to(h.device), L["bq"].double().to(h.device), padding=1)
        acc = acc.to(torch.int64)
        m0 = L["m0"].to(torch.int64).to(h.device).view(1, -1, 1, 1)
        sh = L["sh"].to(torch.int64).to(h.device).view(1, -1, 1, 1)
        y = (acc * m0 + (1 << (sh - 1))) >> sh  # int64, arithmetic shift
        y = torch.clamp(y, 0, QMAX)
        h = F.max_pool2d(y.double(), 2)
    L = q["fc"]
    logits = F.linear(h.flatten(1), L["wq"].double().to(h.device), L["bq"].double().to(h.device))
    return logits.to(torch.int64)


def check_ranges(q, xq):
    """Make sure no intermediate value overflows the hardware word sizes."""
    h = xq.double()
    worst = 0
    for name in LAYERS:
        L = q[name]
        acc = F.conv2d(h, L["wq"].double().to(h.device), L["bq"].double().to(h.device), padding=1)
        worst = max(worst, acc.abs().max().item() * 2 ** M0_BITS)
        m0 = L["m0"].to(torch.int64).to(h.device).view(1, -1, 1, 1)
        sh = L["sh"].to(torch.int64).to(h.device).view(1, -1, 1, 1)
        y = torch.clamp((acc.to(torch.int64) * m0 + (1 << (sh - 1))) >> sh, 0, QMAX)
        h = F.max_pool2d(y.double(), 2)
        print(f"  {name}: max |acc| = {int(acc.abs().max().item()):>9d}  (int32 limit 2147483647), "
              f"shift range {int(L['sh'].min())}..{int(L['sh'].max())}")
    assert worst < 2 ** 53, "float64 evaluation would no longer be exact"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--calib", type=int, default=5000, help="training images used for calibration")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = {k: v.to(device) for k, v in torch.load(HERE / "cnn_folded.pt").items()}
    data = load_cifar(args.data, device)
    xtr, _ = data["train"]
    xte, yte = data["test"]
    cal_idx = torch.randperm(xtr.shape[0], generator=torch.Generator().manual_seed(0))[:args.calib].to(device)
    xcal, ycal = xtr[cal_idx], data["train"][1][cal_idx]

    acc_fp32 = evaluate(lambda x: folded_forward(w, x), xte, yte)
    print(f"FP32 (BN-folded) test accuracy: {acc_fp32 * 100:.2f}%")

    # Pick the activation clipping percentile on calibration (training) data only.
    best = None
    for pct in (100.0, 99.999, 99.99, 99.9):
        ranges = activation_ranges(w, xcal, pct)
        q = quantize(w, ranges)
        acc_cal = evaluate(lambda x: int_forward(q, quantize_input(x, q["s_input"])), xcal, ycal)
        print(f"  clip percentile {pct:>7}: calibration-set INT8 accuracy {acc_cal * 100:.2f}%")
        if best is None or acc_cal > best[0]:
            best = (acc_cal, pct, q)
    _, pct, q = best
    q["clip_percentile"] = pct
    print(f"chosen clip percentile: {pct}")

    xq_te = quantize_input(xte, q["s_input"])
    check_ranges(q, xq_te[:1000])
    acc_int8 = evaluate(lambda xq: int_forward(q, xq), xq_te, yte)
    print(f"INT8 test accuracy: {acc_int8 * 100:.2f}%  (FP32 {acc_fp32 * 100:.2f}%, "
          f"drop {(acc_fp32 - acc_int8) * 100:.2f} points)")

    q["acc_fp32"], q["acc_int8"] = acc_fp32, acc_int8
    q = {k: ({kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
         for k, v in q.items()}
    torch.save(q, HERE / "cnn_int8.pt")
    print(f"saved {HERE / 'cnn_int8.pt'}")


if __name__ == "__main__":
    main()

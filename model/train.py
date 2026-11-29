"""Train the small CIFAR-10 CNN used by every accelerator stage (S0-S5).

Network (HLS-friendly: 3x3 convs with same padding, ReLU, 2x2 max pool, one FC):
    input 3x32x32
    conv1 3->16, 3x3, pad 1, ReLU, maxpool 2  -> 16x16x16
    conv2 16->32, 3x3, pad 1, ReLU, maxpool 2 -> 32x8x8
    conv3 32->32, 3x3, pad 1, ReLU, maxpool 2 -> 32x4x4
    fc    512->10

BatchNorm is used during training only. After training it is folded into the
conv weights/biases, so the hardware sees plain conv + bias + ReLU.

Outputs (in model/):
    cnn_bn.pt          trained model with BatchNorm (state_dict)
    cnn_folded.pt      BN-folded FP32 weights: dict of tensors conv{1,2,3}.{weight,bias}, fc.{weight,bias}
    train_log.csv      per-epoch loss / accuracy

Usage:
    python model/train.py                 # default 40 epochs
    python model/train.py --epochs 10     # quick run
"""

import argparse
import csv
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HERE = Path(__file__).resolve().parent
# Keep the dataset outside OneDrive so it is not synced.
DEFAULT_DATA = Path(os.environ.get("CIFAR10_DIR", Path.home() / "datasets" / "cifar10"))

# Per-channel normalization. The C++ golden model and HLS testbench must use the same values.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

CONV_CH = [(3, 16), (16, 32), (32, 32)]
FC_IN, NUM_CLASSES = 32 * 4 * 4, 10


class CNN(nn.Module):
    """Training-time network (conv -> BN -> ReLU -> pool)."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(i, o, 3, padding=1, bias=False) for i, o in CONV_CH)
        self.bns = nn.ModuleList(nn.BatchNorm2d(o) for _, o in CONV_CH)
        self.fc = nn.Linear(FC_IN, NUM_CLASSES)

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            x = F.max_pool2d(F.relu(bn(conv(x))), 2)
        return self.fc(x.flatten(1))


def folded_forward(w, x):
    """Inference with BN-folded weights: exactly what the hardware computes (in FP32)."""
    for i in range(1, 4):
        x = F.conv2d(x, w[f"conv{i}.weight"], w[f"conv{i}.bias"], padding=1)
        x = F.max_pool2d(F.relu(x), 2)
    return F.linear(x.flatten(1), w["fc.weight"], w["fc.bias"])


def fold_bn(model):
    """Fold each BatchNorm into the preceding conv: W' = W * g/sqrt(v+eps), b' = beta - mu*g/sqrt(v+eps)."""
    w = {}
    for i, (conv, bn) in enumerate(zip(model.convs, model.bns), start=1):
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w[f"conv{i}.weight"] = (conv.weight * scale[:, None, None, None]).detach().clone()
        w[f"conv{i}.bias"] = (bn.bias - bn.running_mean * scale).detach().clone()
    w["fc.weight"] = model.fc.weight.detach().clone()
    w["fc.bias"] = model.fc.bias.detach().clone()
    return w


def load_cifar(data_dir, device):
    """Load the whole dataset onto the GPU as normalized float tensors (CIFAR-10 is small)."""
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = torchvision.datasets.CIFAR10(data_dir, train=train, download=True)
        x = torch.tensor(ds.data, device=device).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        out[split] = ((x - mean) / std, torch.tensor(ds.targets, device=device))
    return out


def augment(x):
    """Random crop (pad 4) + horizontal flip, done on the GPU."""
    n = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (n,), device=x.device)
    dy = torch.randint(0, 9, (n,), device=x.device)
    idx = torch.arange(32, device=x.device)
    rows = (dy[:, None] + idx[None, :])[:, None, :, None]  # n,1,32,1
    cols = (dx[:, None] + idx[None, :])[:, None, None, :]  # n,1,1,32
    out = xp[torch.arange(n, device=x.device)[:, None, None, None],
             torch.arange(3, device=x.device)[None, :, None, None],
             rows, cols]  # n,3,32,32
    flip = torch.rand(n, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


@torch.no_grad()
def evaluate(fn, x, y, bs=1000):
    correct = 0
    for i in range(0, x.shape[0], bs):
        correct += (fn(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / x.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, data: {args.data}")
    data = load_cifar(args.data, device)
    xtr, ytr = data["train"]
    xte, yte = data["test"]

    model = CNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * ((xtr.shape[0] + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    log_rows = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(xtr.shape[0], device=device)
        tot_loss, n = 0.0, 0
        for i in range(0, xtr.shape[0], args.bs):
            idx = perm[i:i + args.bs]
            xb, yb = augment(xtr[idx]), ytr[idx]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * idx.numel()
            n += idx.numel()
        model.eval()
        acc = evaluate(model, xte, yte)
        log_rows.append((ep, tot_loss / n, acc))
        print(f"epoch {ep:3d}  loss {tot_loss / n:.4f}  test acc {acc * 100:.2f}%  ({time.time() - t0:.1f}s)")

    model.eval()
    w = fold_bn(model)
    acc_bn = evaluate(model, xte, yte)
    acc_folded = evaluate(lambda x: folded_forward(w, x), xte, yte)
    print(f"final test acc: with BN {acc_bn * 100:.2f}%, BN-folded {acc_folded * 100:.2f}%")
    assert abs(acc_bn - acc_folded) < 1e-3, "BN folding changed accuracy"

    torch.save(model.state_dict(), HERE / "cnn_bn.pt")
    torch.save({k: v.cpu() for k, v in w.items()}, HERE / "cnn_folded.pt")
    with open(HERE / "train_log.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["epoch", "train_loss", "test_acc"])
        wr.writerows(log_rows)
    print(f"saved {HERE / 'cnn_folded.pt'}")


if __name__ == "__main__":
    main()

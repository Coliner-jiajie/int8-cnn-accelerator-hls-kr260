"""GPU and CPU baseline for the same CNN, for comparison with the FPGA designs.

Runs the BN-folded FP32 network (model/cnn_folded.pt, the exact computation the hardware implements) in PyTorch:
  * single-image latency (batch 1), eager and with a CUDA graph (launch overhead removed),
  * throughput and GPU power versus batch size, FP32 and FP16,
  * CPU latency and throughput,
  * test accuracy of each numeric format (10,000 CIFAR-10 test images).
Writes results/gpu_baseline.csv. Power is the total GPU board power reported by nvidia-smi (sampled every
50 ms while the benchmark loop runs), so it includes the idle power of the laptop GPU.

Usage: python analysis/gpu_baseline.py [--duration 4]
"""

import argparse
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
import train  # noqa: E402  (data loading and normalization shared with training)


def forward(w, x):
    for i in range(1, 4):
        x = F.max_pool2d(F.relu(F.conv2d(x, w[f"conv{i}.weight"], w[f"conv{i}.bias"], padding=1)), 2)
    return F.linear(x.flatten(1), w["fc.weight"], w["fc.bias"])


class PowerLog:
    """Streams GPU power from one long-running nvidia-smi process."""

    def __enter__(self):
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw.instant", "--format=csv,noheader,nounits", "-lms", "50"],
            stdout=subprocess.PIPE, text=True)
        time.sleep(0.3)
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.p.terminate()
        lines = self.p.stdout.read().split()
        self.samples = []
        for s in lines:
            try:
                self.samples.append(float(s))
            except ValueError:
                pass
        self.mean = statistics.mean(self.samples) if self.samples else float("nan")


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def latency_us(fn, n=3000, warm=200):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e6, percentile(ts, 0.99) * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=4.0, help="seconds per throughput measurement")
    ap.add_argument("--weights", default=str(ROOT / "model" / "cnn_folded.pt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "gpu_baseline.csv"))
    args = ap.parse_args()

    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    W = torch.load(args.weights, map_location="cpu")
    data = train.load_cifar(train.DEFAULT_DATA, dev)
    xte, yte = data["test"]
    rows = []

    def add(**kw):
        rows.append(kw)
        print(kw)

    with PowerLog() as idle:
        time.sleep(3)
    idle_w = idle.mean
    print(f"GPU {gpu}, idle power {idle_w:.1f} W, torch {torch.__version__}")

    torch.backends.cudnn.benchmark = True
    for dtype, name in ((torch.float32, "FP32"), (torch.float16, "FP16")):
        w = {k: v.to(dev, dtype) for k, v in W.items()}
        with torch.no_grad():
            acc = sum((forward(w, xte[i:i + 1000].to(dtype)).argmax(1) == yte[i:i + 1000]).sum().item()
                      for i in range(0, 10000, 1000)) / 100
        add(device="gpu", dtype=name, mode="accuracy", batch=10000, value=acc, unit="%")

        x1 = xte[:1].to(dtype)

        def eager():
            with torch.no_grad():
                forward(w, x1)
            torch.cuda.synchronize()

        med, p99 = latency_us(eager)
        add(device="gpu", dtype=name, mode="latency_eager", batch=1, value=round(med, 1), unit="us", p99=round(p99, 1))

        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
            for _ in range(3):
                forward(w, x1)
        torch.cuda.synchronize()
        with torch.cuda.graph(g), torch.no_grad():
            forward(w, x1)

        def replay():
            g.replay()
            torch.cuda.synchronize()

        med, p99 = latency_us(replay)
        add(device="gpu", dtype=name, mode="latency_cudagraph", batch=1, value=round(med, 1), unit="us", p99=round(p99, 1))

        wc = {k: (v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v) for k, v in w.items()}
        for bs in (64, 256, 1024, 4096, 16384):
            x = xte[torch.arange(bs, device=dev) % 10000].to(dtype).contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                for _ in range(10):
                    forward(wc, x)
                torch.cuda.synchronize()
                with PowerLog() as pl:
                    t0 = time.perf_counter()
                    n = 0
                    while time.perf_counter() - t0 < args.duration:
                        forward(wc, x)
                        n += 1
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
            ips = n * bs / dt
            add(device="gpu", dtype=name, mode="throughput", batch=bs, value=round(ips), unit="img/s",
                power_w=round(pl.mean, 1), energy_uj_per_img=round(pl.mean / ips * 1e6, 1),
                power_samples=len(pl.samples))

    # CPU (FP32), same weights
    wc = {k: v.float() for k, v in W.items()}
    threads = torch.get_num_threads()
    x1 = xte[:1].cpu()
    with torch.no_grad():
        med, p99 = latency_us(lambda: forward(wc, x1), n=1000, warm=50)
        add(device="cpu", dtype="FP32", mode="latency_eager", batch=1, value=round(med, 1), unit="us",
            p99=round(p99, 1), threads=threads)
        xb = xte[:256].cpu()
        forward(wc, xb)
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 3:
            forward(wc, xb)
            n += 1
        add(device="cpu", dtype="FP32", mode="throughput", batch=256,
            value=round(n * 256 / (time.perf_counter() - t0)), unit="img/s", threads=threads)

    add(device="gpu", dtype="-", mode="idle_power", batch=0, value=round(idle_w, 1), unit="W", gpu=gpu)
    keys = ["device", "dtype", "mode", "batch", "value", "unit", "p99", "power_w", "energy_uj_per_img",
            "power_samples", "threads", "gpu"]
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

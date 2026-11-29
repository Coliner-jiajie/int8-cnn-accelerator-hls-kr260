# INT8 CNN Inference Accelerator on Kria KR260 (Vitis HLS)

EECS 298 Deep Learning Accelerator Design, UC Irvine, Fall 2026 — Jiajie Su, Boqiu Cheng, Zheng Yao.

A CIFAR-10 CNN (3× conv 3×3 + ReLU + 2×2 max pool, then FC 512→10) implemented in C++ with AMD Vitis HLS 2025.2
for the Kria KR260 (part `xck26-sfvc784-2LV-c`, 200 MHz), optimized in measured stages. All results come from
C simulation (10,000 test images), C synthesis and C/RTL co-simulation.

**Headline:** the final design (S4) runs one image in 15.8 µs at 200 MHz, 5,131× faster than the naive FP32 baseline,
at 79.9% INT8 accuracy, bit-exact against the C++ golden model. Full write-up: [`report/report.pdf`](report/report.pdf).

## Results (C/RTL co-simulation, 200 MHz)

| Design | What changes | Latency | Interval (cycles) | DSP | LUT | Accuracy |
|---|---|---|---|---|---|---|
| S0 | naive FP32 | 81.0 ms | – | 10 | 10,804 | 79.76% |
| S1 | naive INT8 | 10.1 ms | 2,010,703 | 35 | 8,481 | 79.92% |
| S2 | line buffer + sliding window, II = 1 | 167 µs | 33,354 | 270 | 30,942 | 79.92% |
| S2b / S2c / S2d | output-channel parallelism PO = 4/2/1, 8/4/2, 16/4/2 | 71 / 39 / 33 µs | 6,636 (S2d) | 400 / 786 / 834 | 39k / 61k / 65k | 79.92% |
| S3 | S2d + DSP packing (two INT8 products per DSP) | 33 µs | 6,628 | 824 | 96,276 | 79.92% |
| S4 | S2d + layer dataflow with FIFOs | 15.8 µs | 2,901 | 913 | 59,269 | 79.92% |
| S4b | S4 with PO = 8/4/2 (picked by the S5 model) | 15.8 µs | 2,901 | 868 | 56,236 | 79.92% |

All INT8 designs are bit-exact against the C++ golden model. Full table: `results/results.csv`.
S5 (analytical model / DSE): `analysis/s5_model.py`, outputs in `results/s5_*`.

## Layout

```
model/       PyTorch training, INT8 quantization, export to HLS headers and test data
  train.py       train the CNN (BatchNorm folded afterwards) -> cnn_bn.pt, cnn_folded.pt
  quantize.py    integer-only INT8 post-training quantization -> cnn_int8.pt
  export.py      write hls/include/*.h and hls/data/*.bin, NumPy int64 cross-check
hls/
  include/       generated weights and model parameters
  data/          generated test set and reference logits (10,000 images, ~59 MB; not in git, run model/export.py)
  common/        golden model, shared testbench, shared kernel templates
                 (cnn_par.h: S2b-d, cnn_pack.h: S3, cnn_flow.h: S4)
  s0_fp32 ... s4b_flow/   one folder per design (stage.h + cnn.cpp)
  scripts/run_stage.tcl   one Tcl flow for every design (csim / csynth / cosim)
  scripts/collect_results.py   gathers reports into results/results.csv
  run.ps1        Windows wrapper (mirrors sources to a path without spaces)
analysis/s5_model.py   latency/resource model, design space exploration
results/       results.csv, model outputs, plots (plot_results.py)
report/        final report (report.pdf, LaTeX source and figures)
```

## Reproduce

Python 3.12 with torch, torchvision, numpy, matplotlib (CIFAR-10 path: `DEFAULT_DATA` in `model/train.py`).

```
python model/train.py          # FP32 model, ~79.8%
python model/quantize.py       # INT8 model, ~79.9%
python model/export.py         # headers + test data for HLS
```

HLS (Vitis 2025.2 on Windows; Vitis fails on paths with spaces, `run.ps1` handles that; builds go to `D:\eecs298_build`):

```
.\hls\run.ps1 s2d_dse -Steps "csim csynth cosim"
.\hls\run.ps1 s4_flow -Steps "csim csynth cosim" -CosimN 5
python hls/scripts/collect_results.py
python analysis/s5_model.py
python results/plot_results.py
```

On other systems, run `hls/scripts/run_stage.tcl` with `vitis-run --mode hls --tcl` and the environment variables
listed at the top of that script.

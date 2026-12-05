# INT8 CNN Inference Accelerator on AMD Kria KR260 (Vitis HLS)

**81 ms â†’ 15.8 Âµs per image (5,131Ã— faster) at 79.9% CIFAR-10 accuracy, bit-exact against a C++ golden model.**

A CIFAR-10 CNN accelerator written in C++ with AMD Vitis HLS 2025.2 for the Kria KR260
(Zynq UltraScale+ K26, `xck26-sfvc784-2LV-c`, 200 MHz). Starting from a naive FP32 port, each optimization is
built as its own design and measured, and a small analytical model picks the final configuration without
synthesizing every option.

EECS 298 Deep Learning Accelerator Design, UC Irvine, Fall 2026 â€” Jiajie Su.

![Latency by optimization stage](results/ablation_latency.png)

## Highlights

- **Integer-only INT8** post-training quantization (per-channel weights, fixed-point requantization): 79.92% vs 79.77% FP32.
- **Line buffer + sliding window** convolutions at II = 1 with fused max pooling: 60Ã— over naive INT8.
- **Per-layer output-channel parallelism** chosen by an analytical model: another 5Ã—.
- **Layer dataflow**: layers run concurrently as `DATAFLOW` processes connected by pixel FIFOs:
  2.1Ã— lower latency and 2.3Ã— higher throughput (68.9K images/s).
- **Analytical latency/resource model (S5)**: explores all 180 per-layer parallelism configurations in under a second;
  predicted 6,637 vs measured 6,635 cycles, and the dataflow interval within 0.7%.
- Every design passes C simulation on all **10,000 test images** and C/RTL co-simulation.

## Network and architecture

```mermaid
flowchart LR
    I["Input<br/>32Ã—32Ã—3 INT8"] --> C1["conv1 3Ã—3, 16 ch<br/>ReLU + pool"]
    C1 -->|FIFO| C2["conv2 3Ã—3, 32 ch<br/>ReLU + pool"]
    C2 -->|FIFO| C3["conv3 3Ã—3, 32 ch<br/>ReLU + pool"]
    C3 -->|FIFO| F["FC 512 â†’ 10"]
    F --> O["Logits"]
```

Each convolution keeps a line buffer of the previous rows, forms a 3Ã—3Ã—C<sub>in</sub> window per pixel and computes
PO output channels per cycle. In the final design (S4) the four blocks above are concurrent dataflow processes,
so a layer starts as soon as the first rows of its input arrive.

## Results

C/RTL co-simulation at 200 MHz; resources from C synthesis (KR260: 1,248 DSP, 117k LUT).

| Design | What changes | Latency | Interval (cycles) | DSP | LUT | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| S0 | naive FP32 | 81.0 ms | â€“ | 10 | 10,804 | 79.76% |
| S1 | naive INT8 | 10.1 ms | 2,010,703 | 35 | 8,481 | 79.92% |
| S2 | line buffer + sliding window, II = 1 | 167 Âµs | 33,354 | 270 | 30,942 | 79.92% |
| S2b | + output-channel parallelism PO = 4/2/1 | 71 Âµs | â€“ | 400 | 39k | 79.92% |
| S2c | PO = 8/4/2 | 39 Âµs | â€“ | 786 | 61k | 79.92% |
| S2d | PO = 16/4/2 (picked by the S5 model) | 33 Âµs | 6,636 | 834 | 65k | 79.92% |
| S3 | S2d + DSP packing (two INT8 products per DSP) | 33 Âµs | 6,628 | 824 | 96,276 | 79.92% |
| **S4** | **S2d + layer dataflow with FIFOs** | **15.8 Âµs** | **2,901** | 913 | 59,269 | 79.92% |
| S4b | S4 with PO = 8/4/2 (picked by the S5 dataflow objective) | 15.8 Âµs | 2,901 | 868 | 56,236 | 79.92% |

S3 is a negative result: packing is bit-exact but the unpacking logic costs 48% more LUTs for no speedup.
Full table: [`results/results.csv`](results/results.csv).

### Comparison with GPU and CPU

The same BN-folded FP32 network run in PyTorch on a laptop GPU and CPU (`analysis/gpu_baseline.py`,
[`results/gpu_baseline.csv`](results/gpu_baseline.csv)):

| | Latency (batch 1) | Peak throughput | Energy / image |
|---|---:|---:|---:|
| **FPGA S4** (co-sim, 200 MHz) | **15.8 Âµs** | 68.9K img/s | ~43 ÂµJ (est.) |
| GPU FP32 (CUDA graph / eager) | 41.9 / 154 Âµs | 643K img/s | 127 ÂµJ |
| GPU FP16 (CUDA graph / eager) | 38.2 / 207 Âµs | 984K img/s | 93 ÂµJ |
| CPU FP32 | 99.9 Âµs | 49K img/s | â€“ |

The FPGA has 2.4Ã— (vs best GPU) to 9.8Ã— (vs eager FP32) lower single-image latency; the GPU has 9â€“14Ã— higher batch
throughput. The comparison is not equal footing: the GPU is a laptop part under PyTorch (no TensorRT INT8), GPU power
is whole-board, and the FPGA power is a core-only estimate. See the report, Section 8.

**Post-implementation check.** Implementing S4 in Vivado (out of context, `hls/scripts/vivado_power.tcl`,
[`results/fpga_impl.csv`](results/fpga_impl.csv)) gives 210 DSP, 105.7K LUT (90%), WNS âˆ’0.08 ns (about 197 MHz) and
2.98 W vectorless core power, versus 913 DSP / 59K LUT from C synthesis: Vivado maps most INT8 multipliers to LUTs,
so on this device LUTs, not DSPs, are the limit. The same flow for S4b (PO 8/4/2) meets 200 MHz (WNS +0.07 ns) with
67 DSP, 109K LUT (93%), 2.80 W (~41 ÂµJ/image); S2d meets timing with 702 DSP, 69.6K LUT, 1.64 W (~55 ÂµJ/image).

### Design space exploration (S5)

![Predicted latency vs DSP for all 180 configurations](results/s5_dse.png)

Latency model: Î£<sub>layers</sub> [(W+2)Â·C<sub>in</sub> + (H+2)(W+2)Â·C<sub>out</sub>/PO] + 512 + 67 cycles.
Resources are fit as linear in the number of parallel multipliers. Code: [`analysis/s5_model.py`](analysis/s5_model.py).

## Repository layout

```
model/       PyTorch training, INT8 quantization, export to HLS headers and test data
  train.py       train the CNN (BatchNorm folded afterwards)
  quantize.py    integer-only INT8 post-training quantization
  export.py      write hls/include/*.h and hls/data/*.bin, NumPy int64 cross-check
hls/
  include/       generated weights and model parameters
  data/          generated test set and reference logits (not in git, run model/export.py)
  common/        golden model, shared testbench, shared kernel templates
                 (cnn_par.h: S2b-d, cnn_pack.h: S3, cnn_flow.h: S4)
  s0_fp32 ... s4b_flow/   one folder per design (stage.h + cnn.cpp)
  scripts/run_stage.tcl   one Tcl flow for every design (csim / csynth / cosim)
  scripts/collect_results.py   gathers reports into results/results.csv
  scripts/vivado_power.tcl, collect_power.py   out-of-context implementation + power -> results/fpga_impl.csv
  run.ps1        Windows wrapper (mirrors sources to a path without spaces)
analysis/        s5_model.py: latency/resource model and design space exploration
                 gpu_baseline.py: PyTorch GPU/CPU latency, throughput, power for the same network
results/         results.csv, model outputs and plots (plot_results.py)
```

## Reproduce

Python 3.12 with torch, torchvision, numpy and matplotlib (set the CIFAR-10 path in `DEFAULT_DATA` in `model/train.py`):

```
python model/train.py          # FP32 model, ~79.8%
python model/quantize.py       # INT8 model, ~79.9%
python model/export.py         # headers + test data for HLS
```

HLS with Vitis 2025.2 on Windows (`run.ps1` works around Vitis failing on paths with spaces):

```
.\hls\run.ps1 s2d_dse -Steps "csim csynth cosim"
.\hls\run.ps1 s4_flow -Steps "csim csynth cosim" -CosimN 5
python hls/scripts/collect_results.py
python analysis/s5_model.py
python results/plot_results.py
```

On other systems, run `hls/scripts/run_stage.tcl` with `vitis-run --mode hls --tcl` and the environment variables
listed at the top of that script.

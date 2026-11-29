// S4b: S4 dataflow rebalanced for throughput. With dataflow the interval is set by the slowest
// layer (conv2 at PO=4, ~2,900 cycles), so conv1 can drop to PO=8 (~2,400 cycles) without
// lowering throughput, freeing about half of conv1's DSPs.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S4b dataflow, PO=8/4/2"
#define STAGE_FP32 0
#define PO1 8
#define PO2 4
#define PO3 2

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

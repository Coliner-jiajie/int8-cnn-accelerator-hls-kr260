// S2b: S2 + output-channel parallelism, balanced toward conv1 (the S2 bottleneck).
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S2b INT8 pipeline, PO=4/2/1"
#define STAGE_FP32 0
#define PO1 4
#define PO2 2
#define PO3 1

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

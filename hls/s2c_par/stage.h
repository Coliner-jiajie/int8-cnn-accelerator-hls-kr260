// S2c: more aggressive output-channel parallelism than S2b.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S2c INT8 pipeline, PO=8/4/2"
#define STAGE_FP32 0
#define PO1 8
#define PO2 4
#define PO3 2

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

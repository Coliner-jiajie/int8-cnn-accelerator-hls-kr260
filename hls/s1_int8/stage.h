// S1: naive INT8 layer-by-layer kernel (same loop structure as S0, integer arithmetic).
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S1 INT8 naive"
#define STAGE_FP32 0

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

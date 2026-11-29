// S0: naive FP32 layer-by-layer baseline.
#ifndef STAGE_H
#define STAGE_H

#include "model_params.h"

#define STAGE_NAME "S0 FP32 naive"
#define STAGE_FP32 1

void cnn_top(const float in[IMG_C][IMG_H][IMG_W], float out[NUM_CLASSES]);

#endif

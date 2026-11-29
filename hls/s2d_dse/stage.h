// S2d: configuration chosen by the S5 analytical model (analysis/s5_model.py):
// lowest predicted latency within 80% of DSP and LUT.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S2d INT8 pipeline, PO=16/4/2 (S5 DSE pick)"
#define STAGE_FP32 0
#define PO1 16
#define PO2 4
#define PO3 2

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

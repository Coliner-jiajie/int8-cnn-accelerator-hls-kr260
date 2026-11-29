// S3: S2d (PO=16/4/2) + DSP packing, two INT8 products per DSP48E2. Same schedule as S2d,
// so the S2d -> S3 difference isolates the effect of packing on DSP/LUT.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S3 INT8 pipeline + DSP packing, PO=16/4/2"
#define STAGE_FP32 0
#define PO1 16
#define PO2 4
#define PO3 2

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

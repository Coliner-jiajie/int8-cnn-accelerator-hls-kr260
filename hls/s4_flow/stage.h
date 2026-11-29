// S4: S2d (PO=16/4/2) with all layers in one DATAFLOW region connected by FIFOs.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S4 dataflow, PO=16/4/2"
#define STAGE_FP32 0
#define PO1 16
#define PO2 4
#define PO3 2

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

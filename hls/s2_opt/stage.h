// S2: INT8 + line buffers, sliding window, II=1 pipelining, array partitioning.
#ifndef STAGE_H
#define STAGE_H

#include <cstdint>
#include "model_params.h"

#define STAGE_NAME "S2 INT8 line buffer + pipeline"
#define STAGE_FP32 0

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]);

#endif

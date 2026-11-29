// C++ golden reference for the CIFAR-10 CNN. Plain C++ (no HLS types), shared by all stages.
// golden_fp32 matches PyTorch's BN-folded FP32 model; golden_int8 matches model/quantize.py bit for bit.
#ifndef GOLDEN_H
#define GOLDEN_H

#include <cstdint>
#include "model_params.h"

void golden_fp32(const float in[IMG_C][IMG_H][IMG_W], float logits[NUM_CLASSES]);
void golden_int8(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t logits[NUM_CLASSES]);

#endif

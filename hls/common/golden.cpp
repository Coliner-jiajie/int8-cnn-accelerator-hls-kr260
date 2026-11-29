// C++ golden reference. Written for clarity, not speed; never synthesized.
#include "golden.h"
#include "weights_fp32.h"
#include "weights_int8.h"

#include <algorithm>
#include <vector>

namespace {

// ---------------------------------------------------------------- FP32
// conv3x3 (pad 1) + bias + ReLU + 2x2 max pool. in: CI*H*W, out: CO*(H/2)*(W/2), CHW order.
template <int CI, int CO, int H, int W>
void conv_relu_pool_f(const float* in, const float (&w)[CO][CI][3][3], const float (&b)[CO], float* out) {
    std::vector<float> c(CO * H * W);
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = b[co];
                for (int ci = 0; ci < CI; ci++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                acc += w[co][ci][ky][kx] * in[(ci * H + iy) * W + ix];
                        }
                c[(co * H + y) * W + x] = std::max(acc, 0.0f);
            }
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H / 2; y++)
            for (int x = 0; x < W / 2; x++) {
                const float* p = &c[(co * H + 2 * y) * W + 2 * x];
                out[(co * (H / 2) + y) * (W / 2) + x] = std::max(std::max(p[0], p[1]), std::max(p[W], p[W + 1]));
            }
}

// ---------------------------------------------------------------- INT8
// Same layer in integer arithmetic: int32 accumulate, fixed-point requant, clamp to [0,127], pool.
template <int CI, int CO, int H, int W>
void conv_relu_pool_q(const int8_t* in, const int8_t (&w)[CO][CI][3][3], const int32_t (&b)[CO],
                      const int16_t (&m0)[CO], const uint8_t (&sh)[CO], int8_t* out) {
    std::vector<int8_t> c(CO * H * W);
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int64_t acc = b[co];
                for (int ci = 0; ci < CI; ci++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                acc += int64_t(w[co][ci][ky][kx]) * in[(ci * H + iy) * W + ix];
                        }
                int64_t v = (acc * m0[co] + (int64_t(1) << (sh[co] - 1))) >> sh[co];  // arithmetic shift
                c[(co * H + y) * W + x] = int8_t(std::min<int64_t>(std::max<int64_t>(v, 0), 127));
            }
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H / 2; y++)
            for (int x = 0; x < W / 2; x++) {
                const int8_t* p = &c[(co * H + 2 * y) * W + 2 * x];
                out[(co * (H / 2) + y) * (W / 2) + x] = std::max(std::max(p[0], p[1]), std::max(p[W], p[W + 1]));
            }
}

}  // namespace

void golden_fp32(const float in[IMG_C][IMG_H][IMG_W], float logits[NUM_CLASSES]) {
    std::vector<float> a1(C1_OUT * C2_H * C2_W), a2(C2_OUT * C3_H * C3_W), a3(FC_IN);
    conv_relu_pool_f<C1_IN, C1_OUT, C1_H, C1_W>(&in[0][0][0], conv1_w, conv1_b, a1.data());
    conv_relu_pool_f<C2_IN, C2_OUT, C2_H, C2_W>(a1.data(), conv2_w, conv2_b, a2.data());
    conv_relu_pool_f<C3_IN, C3_OUT, C3_H, C3_W>(a2.data(), conv3_w, conv3_b, a3.data());
    for (int o = 0; o < NUM_CLASSES; o++) {
        float acc = fc_b[o];
        for (int i = 0; i < FC_IN; i++) acc += fc_w[o][i] * a3[i];  // a3 is flattened C,H,W like PyTorch
        logits[o] = acc;
    }
}

void golden_int8(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t logits[NUM_CLASSES]) {
    std::vector<int8_t> a1(C1_OUT * C2_H * C2_W), a2(C2_OUT * C3_H * C3_W), a3(FC_IN);
    conv_relu_pool_q<C1_IN, C1_OUT, C1_H, C1_W>(&in[0][0][0], conv1_wq, conv1_bq, conv1_m0, conv1_sh, a1.data());
    conv_relu_pool_q<C2_IN, C2_OUT, C2_H, C2_W>(a1.data(), conv2_wq, conv2_bq, conv2_m0, conv2_sh, a2.data());
    conv_relu_pool_q<C3_IN, C3_OUT, C3_H, C3_W>(a2.data(), conv3_wq, conv3_bq, conv3_m0, conv3_sh, a3.data());
    for (int o = 0; o < NUM_CLASSES; o++) {
        int64_t acc = fc_bq[o];
        for (int i = 0; i < FC_IN; i++) acc += int64_t(fc_wq[o][i]) * a3[i];
        logits[o] = int32_t(acc);
    }
}

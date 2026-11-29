// S1: naive INT8 kernel. Same loop structure as S0 so the S0->S1 difference isolates the effect
// of the data type. Bit-exact with model/quantize.py:
//   acc = sum(wq * xq) + bq                (int32)
//   y   = clamp((acc*m0 + 2^(sh-1)) >> sh, 0, 127)
#include "stage.h"
#include "weights_int8.h"

template <int CI, int CO, int H, int W>
static void conv_relu_pool(const int8_t in[CI][H][W], const int8_t w[CO][CI][3][3], const int32_t b[CO],
                           const int16_t m0[CO], const uint8_t sh[CO], int8_t out[CO][H / 2][W / 2]) {
    int8_t c[CO][H][W];
conv:
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int32_t acc = b[co];
                for (int ci = 0; ci < CI; ci++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) acc += w[co][ci][ky][kx] * in[ci][iy][ix];
                        }
                int64_t v = ((int64_t)acc * m0[co] + ((int64_t)1 << (sh[co] - 1))) >> sh[co];
                c[co][y][x] = v < 0 ? 0 : (v > 127 ? 127 : (int8_t)v);
            }
pool:
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H / 2; y++)
            for (int x = 0; x < W / 2; x++) {
                int8_t m = c[co][2 * y][2 * x];
                if (c[co][2 * y][2 * x + 1] > m) m = c[co][2 * y][2 * x + 1];
                if (c[co][2 * y + 1][2 * x] > m) m = c[co][2 * y + 1][2 * x];
                if (c[co][2 * y + 1][2 * x + 1] > m) m = c[co][2 * y + 1][2 * x + 1];
                out[co][y][x] = m;
            }
}

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]) {
    int8_t a1[C1_OUT][C2_H][C2_W];
    int8_t a2[C2_OUT][C3_H][C3_W];
    int8_t a3[C3_OUT][C3_H / 2][C3_W / 2];
    conv_relu_pool<C1_IN, C1_OUT, C1_H, C1_W>(in, conv1_wq, conv1_bq, conv1_m0, conv1_sh, a1);
    conv_relu_pool<C2_IN, C2_OUT, C2_H, C2_W>(a1, conv2_wq, conv2_bq, conv2_m0, conv2_sh, a2);
    conv_relu_pool<C3_IN, C3_OUT, C3_H, C3_W>(a2, conv3_wq, conv3_bq, conv3_m0, conv3_sh, a3);
fc:
    for (int o = 0; o < NUM_CLASSES; o++) {
        int32_t acc = fc_bq[o];
        for (int c = 0; c < C3_OUT; c++)
            for (int y = 0; y < C3_H / 2; y++)
                for (int x = 0; x < C3_W / 2; x++)
                    acc += fc_wq[o][(c * (C3_H / 2) + y) * (C3_W / 2) + x] * a3[c][y][x];
        out[o] = acc;
    }
}

// S0: naive FP32 layer-by-layer kernel. No optimization pragmas: this is the baseline.
// Each layer writes its full conv output to an on-chip buffer, then pools it.
#include "stage.h"
#include "weights_fp32.h"

template <int CI, int CO, int H, int W>
static void conv_relu_pool(const float in[CI][H][W], const float w[CO][CI][3][3], const float b[CO],
                           float out[CO][H / 2][W / 2]) {
    float c[CO][H][W];
conv:
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = b[co];
                for (int ci = 0; ci < CI; ci++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) acc += w[co][ci][ky][kx] * in[ci][iy][ix];
                        }
                c[co][y][x] = acc > 0.0f ? acc : 0.0f;
            }
pool:
    for (int co = 0; co < CO; co++)
        for (int y = 0; y < H / 2; y++)
            for (int x = 0; x < W / 2; x++) {
                float m = c[co][2 * y][2 * x];
                if (c[co][2 * y][2 * x + 1] > m) m = c[co][2 * y][2 * x + 1];
                if (c[co][2 * y + 1][2 * x] > m) m = c[co][2 * y + 1][2 * x];
                if (c[co][2 * y + 1][2 * x + 1] > m) m = c[co][2 * y + 1][2 * x + 1];
                out[co][y][x] = m;
            }
}

void cnn_top(const float in[IMG_C][IMG_H][IMG_W], float out[NUM_CLASSES]) {
    float a1[C1_OUT][C2_H][C2_W];
    float a2[C2_OUT][C3_H][C3_W];
    float a3[C3_OUT][C3_H / 2][C3_W / 2];
    conv_relu_pool<C1_IN, C1_OUT, C1_H, C1_W>(in, conv1_w, conv1_b, a1);
    conv_relu_pool<C2_IN, C2_OUT, C2_H, C2_W>(a1, conv2_w, conv2_b, a2);
    conv_relu_pool<C3_IN, C3_OUT, C3_H, C3_W>(a2, conv3_w, conv3_b, a3);
fc:
    for (int o = 0; o < NUM_CLASSES; o++) {
        float acc = fc_b[o];
        for (int c = 0; c < C3_OUT; c++)
            for (int y = 0; y < C3_H / 2; y++)
                for (int x = 0; x < C3_W / 2; x++)
                    acc += fc_w[o][(c * (C3_H / 2) + y) * (C3_W / 2) + x] * a3[c][y][x];
        out[o] = acc;
    }
}

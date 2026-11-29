// S2: optimized INT8 kernel, bit-exact with S1.
//
// Per conv layer, one pipelined loop over (padded row r, padded col c, output channel co), II=1:
//   * when co == 0, one new input pixel (all CI channels) enters: it shifts the 3x3xCI window
//     registers and updates a 2-row line buffer, so every input pixel is read exactly once;
//   * every iteration computes one output channel of one output pixel: CI*9 multiplies in parallel
//     (adder tree), then requant + ReLU;
//   * 2x2 max pooling is fused: a half-row buffer keeps partial maxima, so the full-resolution
//     conv output is never stored.
// Cycles per layer ~= (H+2)*(W+2)*CO.  Parallel MACs per layer = CI*9 (27 / 144 / 288).
// FC: one input element per cycle, 10 outputs in parallel (512 cycles).
#include "stage.h"
#include "weights_int8.h"

template <int CI, int CO, int H, int W>
static void conv_layer(const int8_t in[CI][H][W], const int8_t w[CO][CI][3][3], const int32_t b[CO],
                       const int16_t m0[CO], const uint8_t sh[CO], int8_t out[CO][H / 2][W / 2]) {
    int8_t line[2][W + 2][CI];  // padded rows r-2 and r-1
    int8_t win[3][3][CI];       // win[ky][kx][ci] = padded input (r-2+ky, c-2+kx)
    int8_t pool_row[W / 2][CO]; // max over the 2 pixels of the even row
    int8_t pool_tmp[CO];        // max of the left pixel of the current 2-pixel pair
#pragma HLS ARRAY_PARTITION variable=line complete dim=1
#pragma HLS ARRAY_PARTITION variable=line complete dim=3
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

    // line buffer starts as zero padding
init:
    for (int c = 0; c < W + 2; c++)
        for (int ci = 0; ci < CI; ci++) {
#pragma HLS PIPELINE II=1
            line[0][c][ci] = 0;
            line[1][c][ci] = 0;
        }

rows:
    for (int r = 0; r < H + 2; r++) {
    cols:
        for (int c = 0; c < W + 2; c++) {
        chans:
            for (int co = 0; co < CO; co++) {
#pragma HLS PIPELINE II=1
                if (co == 0) {
                    bool inside = r >= 1 && r <= H && c >= 1 && c <= W;
                shift:
                    for (int ci = 0; ci < CI; ci++) {
                        int8_t px = inside ? in[ci][r - 1][c - 1] : (int8_t)0;
                        for (int ky = 0; ky < 3; ky++) {
                            win[ky][0][ci] = win[ky][1][ci];
                            win[ky][1][ci] = win[ky][2][ci];
                        }
                        win[0][2][ci] = line[0][c][ci];
                        win[1][2][ci] = line[1][c][ci];
                        win[2][2][ci] = px;
                        line[0][c][ci] = line[1][c][ci];
                        line[1][c][ci] = px;
                    }
                }
                if (r >= 2 && c >= 2) {
                    int y = r - 2, x = c - 2;
                    int32_t acc = b[co];
                mac:
                    for (int ci = 0; ci < CI; ci++)
                        for (int ky = 0; ky < 3; ky++)
                            for (int kx = 0; kx < 3; kx++) acc += w[co][ci][ky][kx] * win[ky][kx][ci];
                    int64_t v64 = ((int64_t)acc * m0[co] + ((int64_t)1 << (sh[co] - 1))) >> sh[co];
                    int8_t v = v64 < 0 ? (int8_t)0 : (v64 > 127 ? (int8_t)127 : (int8_t)v64);

                    // fused 2x2 max pool
                    if ((y & 1) == 0) {
                        if ((x & 1) == 0) pool_tmp[co] = v;
                        else pool_row[x >> 1][co] = v > pool_tmp[co] ? v : pool_tmp[co];
                    } else {
                        if ((x & 1) == 0) {
                            int8_t p = pool_row[x >> 1][co];
                            pool_tmp[co] = v > p ? v : p;
                        } else {
                            out[co][y >> 1][x >> 1] = v > pool_tmp[co] ? v : pool_tmp[co];
                        }
                    }
                }
            }
        }
    }
}

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]) {
#pragma HLS ARRAY_PARTITION variable=in complete dim=1
    // weights: all CI*9 taps of one output channel readable in one cycle
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=fc_wq complete dim=1

    // feature maps: the next layer reads all channels of one pixel per cycle
    int8_t a1[C1_OUT][C2_H][C2_W];
    int8_t a2[C2_OUT][C3_H][C3_W];
    int8_t a3[C3_OUT][C3_H / 2][C3_W / 2];
#pragma HLS ARRAY_PARTITION variable=a1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a3 complete dim=1

    conv_layer<C1_IN, C1_OUT, C1_H, C1_W>(in, conv1_wq, conv1_bq, conv1_m0, conv1_sh, a1);
    conv_layer<C2_IN, C2_OUT, C2_H, C2_W>(a1, conv2_wq, conv2_bq, conv2_m0, conv2_sh, a2);
    conv_layer<C3_IN, C3_OUT, C3_H, C3_W>(a2, conv3_wq, conv3_bq, conv3_m0, conv3_sh, a3);

    int32_t acc[NUM_CLASSES];
#pragma HLS ARRAY_PARTITION variable=acc complete
fc_init:
    for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS UNROLL
        acc[o] = fc_bq[o];
    }
fc:
    for (int c = 0; c < C3_OUT; c++)
        for (int y = 0; y < C3_H / 2; y++)
            for (int x = 0; x < C3_W / 2; x++) {
#pragma HLS PIPELINE II=1
                int8_t v = a3[c][y][x];
                int i = (c * (C3_H / 2) + y) * (C3_W / 2) + x;
                for (int o = 0; o < NUM_CLASSES; o++) acc[o] += fc_wq[o][i] * v;
            }
fc_out:
    for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS PIPELINE II=1
        out[o] = acc[o];
    }
}

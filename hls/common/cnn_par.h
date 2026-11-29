// S2b/S2c kernel body: S2 plus output-channel parallelism.
//
// Same line-buffer / sliding-window / fused-pool structure as S2, but every pipelined iteration
// (II=1) computes PO output channels of the current pixel at once (PO * CI * 9 parallel MACs).
// Cycles per layer ~= (H+2)*(W+2)*CO/PO.
//
// The including stage.h must define PO1, PO2, PO3 (output channels per cycle for conv1..3);
// each must divide that layer's output channel count. Bit-exact with S1/S2.
#ifndef CNN_PAR_H
#define CNN_PAR_H

#include "weights_int8.h"

template <int CI, int CO, int H, int W, int PO>
static void conv_layer_par(const int8_t in[CI][H][W], const int8_t w[CO][CI][3][3], const int32_t b[CO],
                           const int16_t m0[CO], const uint8_t sh[CO], int8_t out[CO][H / 2][W / 2]) {
    static_assert(CO % PO == 0, "PO must divide CO");
    int8_t line[2][W + 2][CI];
    int8_t win[3][3][CI];
    int8_t pool_row[W / 2][CO];
    int8_t pool_tmp[CO];
#pragma HLS ARRAY_PARTITION variable=line complete dim=1
#pragma HLS ARRAY_PARTITION variable=line complete dim=3
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
#pragma HLS ARRAY_PARTITION variable=pool_row cyclic factor=PO dim=2
#pragma HLS ARRAY_PARTITION variable=pool_tmp cyclic factor=PO dim=1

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
        groups:
            for (int g = 0; g < CO / PO; g++) {
#pragma HLS PIPELINE II=1
                if (g == 0) {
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
                par:
                    for (int p = 0; p < PO; p++) {
                        int co = g * PO + p;
                        int32_t acc = b[co];
                    mac:
                        for (int ci = 0; ci < CI; ci++)
                            for (int ky = 0; ky < 3; ky++)
                                for (int kx = 0; kx < 3; kx++) acc += w[co][ci][ky][kx] * win[ky][kx][ci];
                        int64_t v64 = ((int64_t)acc * m0[co] + ((int64_t)1 << (sh[co] - 1))) >> sh[co];
                        int8_t v = v64 < 0 ? (int8_t)0 : (v64 > 127 ? (int8_t)127 : (int8_t)v64);
                        if ((y & 1) == 0) {
                            if ((x & 1) == 0) pool_tmp[co] = v;
                            else pool_row[x >> 1][co] = v > pool_tmp[co] ? v : pool_tmp[co];
                        } else {
                            if ((x & 1) == 0) {
                                int8_t q = pool_row[x >> 1][co];
                                pool_tmp[co] = v > q ? v : q;
                            } else {
                                out[co][y >> 1][x >> 1] = v > pool_tmp[co] ? v : pool_tmp[co];
                            }
                        }
                    }
                }
            }
        }
    }
}

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]) {
#pragma HLS ARRAY_PARTITION variable=in complete dim=1
    // weights: PO output channels x all CI*9 taps readable per cycle
#pragma HLS ARRAY_PARTITION variable=conv1_wq cyclic factor=PO1 dim=1
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv1_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv2_wq cyclic factor=PO2 dim=1
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv2_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv3_wq cyclic factor=PO3 dim=1
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv3_wq complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv1_bq cyclic factor=PO1
#pragma HLS ARRAY_PARTITION variable=conv1_m0 cyclic factor=PO1
#pragma HLS ARRAY_PARTITION variable=conv1_sh cyclic factor=PO1
#pragma HLS ARRAY_PARTITION variable=conv2_bq cyclic factor=PO2
#pragma HLS ARRAY_PARTITION variable=conv2_m0 cyclic factor=PO2
#pragma HLS ARRAY_PARTITION variable=conv2_sh cyclic factor=PO2
#pragma HLS ARRAY_PARTITION variable=conv3_bq cyclic factor=PO3
#pragma HLS ARRAY_PARTITION variable=conv3_m0 cyclic factor=PO3
#pragma HLS ARRAY_PARTITION variable=conv3_sh cyclic factor=PO3
#pragma HLS ARRAY_PARTITION variable=fc_wq complete dim=1

    int8_t a1[C1_OUT][C2_H][C2_W];
    int8_t a2[C2_OUT][C3_H][C3_W];
    int8_t a3[C3_OUT][C3_H / 2][C3_W / 2];
#pragma HLS ARRAY_PARTITION variable=a1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a3 complete dim=1

    conv_layer_par<C1_IN, C1_OUT, C1_H, C1_W, PO1>(in, conv1_wq, conv1_bq, conv1_m0, conv1_sh, a1);
    conv_layer_par<C2_IN, C2_OUT, C2_H, C2_W, PO2>(a1, conv2_wq, conv2_bq, conv2_m0, conv2_sh, a2);
    conv_layer_par<C3_IN, C3_OUT, C3_H, C3_W, PO3>(a2, conv3_wq, conv3_bq, conv3_m0, conv3_sh, a3);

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

#endif

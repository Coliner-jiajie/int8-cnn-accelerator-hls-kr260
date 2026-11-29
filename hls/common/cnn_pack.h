// S3 kernel body: S2-family pipeline + DSP packing (two INT8 products per DSP48E2).
//
// The PO output channels computed in one cycle share the same window activation x, so the weights
// of channels 2q (low) and 2q+1 (high) are pre-packed into one 27-bit operand
//     wp = w[2q+1] * 2^18 + w[2q]                       (weights_int8.h: convN_wp)
// and one 27x18 DSP multiply gives both products:
//     P  = wp * x = w_hi*x * 2^18 + w_lo*x
//     lo = sign-extended P[17:0]           = w_lo*x   (|w_lo*x| <= 127*127 < 2^17)
//     hi = (P >> 18) + (lo < 0 ? 1 : 0)    = w_hi*x   (undo the borrow from a negative low part)
// This is exact, so the kernel stays bit-exact with S1/S2. PO1..PO3 must be even.
#ifndef CNN_PACK_H
#define CNN_PACK_H

#include <ap_int.h>
#include "weights_int8.h"

static inline int8_t requant(int32_t acc, int16_t m0, uint8_t sh) {
#pragma HLS INLINE
    int64_t v = ((int64_t)acc * m0 + ((int64_t)1 << (sh - 1))) >> sh;
    return v < 0 ? (int8_t)0 : (v > 127 ? (int8_t)127 : (int8_t)v);
}

template <int CI, int CO, int H, int W, int PO>
static void conv_layer_pack(const int8_t in[CI][H][W], const int32_t wp[CO / 2][CI][3][3], const int32_t b[CO],
                            const int16_t m0[CO], const uint8_t sh[CO], int8_t out[CO][H / 2][W / 2]) {
    static_assert(CO % PO == 0 && PO % 2 == 0, "PO must be even and divide CO");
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
                pairs:
                    for (int j = 0; j < PO / 2; j++) {
                        int q = g * (PO / 2) + j;
                        int co_lo = 2 * q, co_hi = 2 * q + 1;
                        int32_t acc_lo = b[co_lo], acc_hi = b[co_hi];
                    mac:
                        for (int ci = 0; ci < CI; ci++)
                            for (int ky = 0; ky < 3; ky++)
                                for (int kx = 0; kx < 3; kx++) {
                                    ap_int<27> wv = wp[q][ci][ky][kx];
                                    ap_int<8> xv = win[ky][kx][ci];
                                    ap_int<45> P = wv * xv;
#pragma HLS BIND_OP variable=P op=mul impl=dsp
                                    ap_int<18> lo = P.range(17, 0);
                                    ap_int<27> hi = (P >> 18) + (lo < 0 ? 1 : 0);
                                    acc_lo += (int32_t)lo;
                                    acc_hi += (int32_t)hi;
                                }
                        int8_t vv[2] = {requant(acc_lo, m0[co_lo], sh[co_lo]), requant(acc_hi, m0[co_hi], sh[co_hi])};
                    pool2:
                        for (int k = 0; k < 2; k++) {
                            int co = 2 * q + k;
                            int8_t v = vv[k];
                            if ((y & 1) == 0) {
                                if ((x & 1) == 0) pool_tmp[co] = v;
                                else pool_row[x >> 1][co] = v > pool_tmp[co] ? v : pool_tmp[co];
                            } else {
                                if ((x & 1) == 0) {
                                    int8_t t = pool_row[x >> 1][co];
                                    pool_tmp[co] = v > t ? v : t;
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
}

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]) {
#pragma HLS ARRAY_PARTITION variable=in complete dim=1
#pragma HLS ARRAY_PARTITION variable=conv1_wp cyclic factor=PO1/2 dim=1
#pragma HLS ARRAY_PARTITION variable=conv1_wp complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv1_wp complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv1_wp complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv2_wp cyclic factor=PO2/2 dim=1
#pragma HLS ARRAY_PARTITION variable=conv2_wp complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv2_wp complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv2_wp complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv3_wp cyclic factor=PO3/2 dim=1
#pragma HLS ARRAY_PARTITION variable=conv3_wp complete dim=2
#pragma HLS ARRAY_PARTITION variable=conv3_wp complete dim=3
#pragma HLS ARRAY_PARTITION variable=conv3_wp complete dim=4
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

    conv_layer_pack<C1_IN, C1_OUT, C1_H, C1_W, PO1>(in, conv1_wp, conv1_bq, conv1_m0, conv1_sh, a1);
    conv_layer_pack<C2_IN, C2_OUT, C2_H, C2_W, PO2>(a1, conv2_wp, conv2_bq, conv2_m0, conv2_sh, a2);
    conv_layer_pack<C3_IN, C3_OUT, C3_H, C3_W, PO3>(a2, conv3_wp, conv3_bq, conv3_m0, conv3_sh, a3);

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

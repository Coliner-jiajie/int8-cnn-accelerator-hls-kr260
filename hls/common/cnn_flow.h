// S4 kernel body: S2-family layers connected by FIFOs in one DATAFLOW region.
//
// Each layer is a separate process that reads input pixels (all CI channels of one pixel per
// token) in raster order from a stream and writes pooled output pixels (all CO channels) in
// raster order to the next stream. Layers therefore overlap within one image, and consecutive
// images overlap across layers, so the initiation interval is set by the slowest layer instead
// of the sum of all layers. The conv arithmetic is identical to cnn_par.h, so S4 stays bit-exact.
//
// The including stage.h must define PO1, PO2, PO3.
#ifndef CNN_FLOW_H
#define CNN_FLOW_H

#include <hls_stream.h>
#include "weights_int8.h"

template <int N>
struct pix {
    int8_t d[N];
};

static void read_input(const int8_t in[IMG_C][IMG_H][IMG_W], hls::stream<pix<IMG_C> > &s) {
read_px:
    for (int y = 0; y < IMG_H; y++)
        for (int x = 0; x < IMG_W; x++) {
#pragma HLS PIPELINE II=1
            pix<IMG_C> p;
            for (int c = 0; c < IMG_C; c++) p.d[c] = in[c][y][x];
            s.write(p);
        }
}

template <int CI, int CO, int H, int W, int PO>
static void conv_stream(hls::stream<pix<CI> > &sin, const int8_t w[CO][CI][3][3], const int32_t b[CO],
                        const int16_t m0[CO], const uint8_t sh[CO], hls::stream<pix<CO> > &sout) {
    static_assert(CO % PO == 0, "PO must divide CO");
    int8_t line[2][W + 2][CI];
    int8_t win[3][3][CI];
    int8_t pool_row[W / 2][CO];
    int8_t pool_tmp[CO];
    pix<CO> outv;
#pragma HLS ARRAY_PARTITION variable=line complete dim=1
#pragma HLS ARRAY_PARTITION variable=line complete dim=3
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
#pragma HLS ARRAY_PARTITION variable=pool_row cyclic factor=PO dim=2
#pragma HLS ARRAY_PARTITION variable=pool_tmp cyclic factor=PO dim=1
#pragma HLS ARRAY_PARTITION variable=outv.d complete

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
                    pix<CI> px;
                    if (inside) px = sin.read();
                shift:
                    for (int ci = 0; ci < CI; ci++) {
                        int8_t v = inside ? px.d[ci] : (int8_t)0;
                        for (int ky = 0; ky < 3; ky++) {
                            win[ky][0][ci] = win[ky][1][ci];
                            win[ky][1][ci] = win[ky][2][ci];
                        }
                        win[0][2][ci] = line[0][c][ci];
                        win[1][2][ci] = line[1][c][ci];
                        win[2][2][ci] = v;
                        line[0][c][ci] = line[1][c][ci];
                        line[1][c][ci] = v;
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
                                outv.d[co] = v > pool_tmp[co] ? v : pool_tmp[co];
                            }
                        }
                    }
                    if ((y & 1) && (x & 1) && g == CO / PO - 1) sout.write(outv);
                }
            }
        }
    }
}

static void fc_stream(hls::stream<pix<C3_OUT> > &sin, int32_t out[NUM_CLASSES]) {
    constexpr int NPIX = (C3_H / 2) * (C3_W / 2);
    int32_t acc[NUM_CLASSES];
    pix<C3_OUT> px;
#pragma HLS ARRAY_PARTITION variable=acc complete
#pragma HLS ARRAY_PARTITION variable=px.d complete
fc_init:
    for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS UNROLL
        acc[o] = fc_bq[o];
    }
fc:
    for (int p = 0; p < NPIX; p++)
        for (int c = 0; c < C3_OUT; c++) {
#pragma HLS PIPELINE II=1
            if (c == 0) px = sin.read();
            int8_t v = px.d[c];
            int i = c * NPIX + p;  // PyTorch flatten order: channel-major
            for (int o = 0; o < NUM_CLASSES; o++) acc[o] += fc_wq[o][i] * v;
        }
fc_out:
    for (int o = 0; o < NUM_CLASSES; o++) {
#pragma HLS PIPELINE II=1
        out[o] = acc[o];
    }
}

void cnn_top(const int8_t in[IMG_C][IMG_H][IMG_W], int32_t out[NUM_CLASSES]) {
#pragma HLS ARRAY_PARTITION variable=in complete dim=1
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
#pragma HLS DATAFLOW

    hls::stream<pix<IMG_C> > s0("s0");
    hls::stream<pix<C1_OUT> > s1("s1");
    hls::stream<pix<C2_OUT> > s2("s2");
    hls::stream<pix<C3_OUT> > s3("s3");
#pragma HLS STREAM variable=s0 depth=64
#pragma HLS STREAM variable=s1 depth=64
#pragma HLS STREAM variable=s2 depth=64
#pragma HLS STREAM variable=s3 depth=16

    read_input(in, s0);
    conv_stream<C1_IN, C1_OUT, C1_H, C1_W, PO1>(s0, conv1_wq, conv1_bq, conv1_m0, conv1_sh, s1);
    conv_stream<C2_IN, C2_OUT, C2_H, C2_W, PO2>(s1, conv2_wq, conv2_bq, conv2_m0, conv2_sh, s2);
    conv_stream<C3_IN, C3_OUT, C3_H, C3_W, PO3>(s2, conv3_wq, conv3_bq, conv3_m0, conv3_sh, s3);
    fc_stream(s3, out);
}

#endif

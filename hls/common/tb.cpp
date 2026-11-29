// Shared testbench for every stage (S0..S5).
//
// Each stage directory provides "stage.h", which must define
//   STAGE_NAME   string literal
//   STAGE_FP32   1 for float stages:  void cnn_top(const float  in[3][32][32], float   out[10])
//                0 for int8 stages:   void cnn_top(const int8_t in[3][32][32], int32_t out[10])
//
// Usage (C simulation / co-simulation argv):  tb [num_images] [data_dir]
//   num_images defaults to all 10000; co-simulation passes a small number.
//   data_dir defaults to DATA_DIR (set by the Tcl script).
//
// Checks, per image:
//   golden vs Python reference (validates the C++ golden model itself)
//   DUT    vs golden            (validates the kernel)
// INT8 stages must match bit for bit. FP32 stages must agree within a small tolerance.
// Returns 0 only if every check passes (required for co-simulation to report PASS).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "golden.h"
#include "stage.h"

#ifndef DATA_DIR
#define DATA_DIR "../data"
#endif

static const int N_TOTAL = 10000;
static const int IMG_SIZE = IMG_C * IMG_H * IMG_W;

template <typename T>
static bool load(const std::string& path, std::vector<T>& v, size_t count) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("ERROR: cannot open %s\n", path.c_str()); return false; }
    v.resize(count);
    size_t got = std::fread(v.data(), sizeof(T), count, f);
    std::fclose(f);
    if (got != count) { std::printf("ERROR: %s: read %zu of %zu items\n", path.c_str(), got, count); return false; }
    return true;
}

template <typename T>
static int argmax(const T* v) {
    int best = 0;
    for (int i = 1; i < NUM_CLASSES; i++) if (v[i] > v[best]) best = i;
    return best;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : N_TOTAL;
    if (n <= 0 || n > N_TOTAL) n = N_TOTAL;
    std::string dir = argc > 2 ? argv[2] : DATA_DIR;
    std::printf("=== %s: %d images, data from %s ===\n", STAGE_NAME, n, dir.c_str());

    std::vector<uint8_t> labels;
    if (!load(dir + "/labels.bin", labels, N_TOTAL)) return 1;

    int correct_dut = 0, correct_gold = 0, gold_vs_ref_bad = 0, dut_vs_gold_bad = 0;

#if STAGE_FP32
    std::vector<uint8_t> raw;
    std::vector<float> ref;
    if (!load(dir + "/test_u8.bin", raw, size_t(N_TOTAL) * IMG_SIZE)) return 1;
    if (!load(dir + "/ref_logits_fp32.bin", ref, size_t(N_TOTAL) * NUM_CLASSES)) return 1;
    const float TOL = 1e-3f;  // absolute logit tolerance (logits are O(10))
    float max_err_ref = 0, max_err_dut = 0;
    static float img[IMG_C][IMG_H][IMG_W];
    for (int k = 0; k < n; k++) {
        // Same float32 operations, in the same order, as model/export.py.
        for (int c = 0; c < IMG_C; c++)
            for (int y = 0; y < IMG_H; y++)
                for (int x = 0; x < IMG_W; x++)
                    img[c][y][x] = (raw[size_t(k) * IMG_SIZE + (c * IMG_H + y) * IMG_W + x] / 255.0f - NORM_MEAN[c]) / NORM_STD[c];
        float gold[NUM_CLASSES], dut[NUM_CLASSES];
        golden_fp32(img, gold);
        cnn_top(img, dut);
        float e_ref = 0, e_dut = 0;
        for (int i = 0; i < NUM_CLASSES; i++) {
            e_ref = std::fmax(e_ref, std::fabs(gold[i] - ref[size_t(k) * NUM_CLASSES + i]));
            e_dut = std::fmax(e_dut, std::fabs(dut[i] - gold[i]));
        }
        max_err_ref = std::fmax(max_err_ref, e_ref);
        max_err_dut = std::fmax(max_err_dut, e_dut);
        if (e_ref > TOL) gold_vs_ref_bad++;
        if (e_dut > TOL) dut_vs_gold_bad++;
        correct_gold += argmax(gold) == labels[k];
        correct_dut += argmax(dut) == labels[k];
    }
    std::printf("max |golden - python| = %.3g, max |dut - golden| = %.3g (tolerance %.0e)\n", max_err_ref, max_err_dut, TOL);
#else
    std::vector<int8_t> inq;
    std::vector<int32_t> ref;
    if (!load(dir + "/test_q8.bin", inq, size_t(N_TOTAL) * IMG_SIZE)) return 1;
    if (!load(dir + "/ref_logits_int8.bin", ref, size_t(N_TOTAL) * NUM_CLASSES)) return 1;
    static int8_t img[IMG_C][IMG_H][IMG_W];
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < IMG_SIZE; i++) (&img[0][0][0])[i] = inq[size_t(k) * IMG_SIZE + i];
        int32_t gold[NUM_CLASSES], dut[NUM_CLASSES];
        golden_int8(img, gold);
        cnn_top(img, dut);
        bool bad_ref = false, bad_dut = false;
        for (int i = 0; i < NUM_CLASSES; i++) {
            bad_ref |= gold[i] != ref[size_t(k) * NUM_CLASSES + i];
            bad_dut |= dut[i] != gold[i];
        }
        if (bad_dut && dut_vs_gold_bad < 3) {
            std::printf("mismatch on image %d:\n  golden:", k);
            for (int i = 0; i < NUM_CLASSES; i++) std::printf(" %d", gold[i]);
            std::printf("\n  dut:   ");
            for (int i = 0; i < NUM_CLASSES; i++) std::printf(" %d", dut[i]);
            std::printf("\n");
        }
        gold_vs_ref_bad += bad_ref;
        dut_vs_gold_bad += bad_dut;
        correct_gold += argmax(gold) == labels[k];
        correct_dut += argmax(dut) == labels[k];
    }
#endif

    std::printf("golden vs python mismatches: %d / %d\n", gold_vs_ref_bad, n);
    std::printf("dut    vs golden mismatches: %d / %d\n", dut_vs_gold_bad, n);
    std::printf("accuracy: dut %.2f%%, golden %.2f%%\n", 100.0 * correct_dut / n, 100.0 * correct_gold / n);
    bool pass = gold_vs_ref_bad == 0 && dut_vs_gold_bad == 0;
    std::printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/fvs_rattle.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static void score_scalar_ref(double* out, const double* q, const double* flat, size_t d, size_t n) {
    for (size_t r = 0; r < n; r++) {
        double sum = 0.0, corr = 0.0;
        const double* row = flat + r * d;
        for (size_t j = 0; j < d; j++) {
            double val = q[j] * row[j];
            double next = sum + val;
            if (fabs(sum) >= fabs(val)) {
                corr += (sum - next) + val;
            } else {
                corr += (val - next) + sum;
            }
            sum = next;
        }
        out[r] = sum + corr;
    }
}

static int check_bits(const char* label, const double* a, const double* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint64_t ua, ub;
        memcpy(&ua, &a[i], 8);
        memcpy(&ub, &b[i], 8);
        if (ua != ub) {
            fprintf(stderr, "MISMATCH %s at %zu: 0x%016llx vs 0x%016llx\n",
                    label, i, (unsigned long long)ua, (unsigned long long)ub);
            return 1;
        }
    }
    return 0;
}

static int verify_shape(size_t n, size_t d, uint64_t seed) {
    double* q = (double*)malloc((d ? d : 1) * sizeof(double));
    double* flat = (double*)malloc((n * d ? n * d : 1) * sizeof(double));
    double* o_ref = (double*)malloc((n ? n : 1) * sizeof(double));
    double* o_rb = (double*)malloc((n ? n : 1) * sizeof(double));
    double* o_ro = (double*)malloc((n ? n : 1) * sizeof(double));

    uint64_t s = seed;
    for (size_t j = 0; j < d; j++) {
        s = s * 6364136223846793005ULL + 1ULL;
        q[j] = ((double)(s >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
    }
    for (size_t k = 0; k < n * d; k++) {
        s = s * 6364136223846793005ULL + 1ULL;
        flat[k] = ((double)(s >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
    }
    if (d >= 3 && n >= 1) {
        q[0] = 1e16; q[1] = 1.0; q[2] = -1e16;
        flat[0] = 1.0; flat[1] = 1.0; flat[2] = 1.0;
    }

    score_scalar_ref(o_ref, q, flat, d, n);
    fvs_rattle_score_rows_base(o_rb, n, q, d, flat, n * d, d, n);
    fvs_rattle_score_rows_opt(o_ro, n, q, d, flat, n * d, d, n);

    int err = 0;
    err |= check_bits("ref vs rattle_base", o_ref, o_rb, n);
    err |= check_bits("ref vs rattle_opt", o_ref, o_ro, n);

    free(q); free(flat); free(o_ref); free(o_rb); free(o_ro);
    return err;
}

static void bench(size_t n, size_t d, int iters) {
    double* q = (double*)malloc(d * sizeof(double));
    double* flat = (double*)malloc(n * d * sizeof(double));
    double* o = (double*)malloc(n * sizeof(double));
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (size_t j = 0; j < d; j++) { s = s * 6364136223846793005ULL + 1ULL; q[j] = ((double)(s >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0; }
    for (size_t k = 0; k < n * d; k++) { s = s * 6364136223846793005ULL + 1ULL; flat[k] = ((double)(s >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0; }

    fvs_rattle_score_rows_base(o, n, q, d, flat, n * d, d, n);
    double t0 = now_ns();
    for (int i = 0; i < iters; i++) fvs_rattle_score_rows_base(o, n, q, d, flat, n * d, d, n);
    double db = (now_ns() - t0) / iters;

    t0 = now_ns();
    for (int i = 0; i < iters; i++) fvs_rattle_score_rows_opt(o, n, q, d, flat, n * d, d, n);
    double do_ = (now_ns() - t0) / iters;

    printf("(%4zu x %3zu): rattle_base=%7.1fus rattle_opt=%7.1fus (%.2fx)\n", n, d, db/1e3, do_/1e3, db/do_);
    free(q); free(flat); free(o);
}

int main(void) {
    const size_t shapes[][2] = {{0,0},{0,5},{3,0},{1,3},{3,7},{4,4},{5,11},{17,37},{64,64},{100,128}};
    size_t ns = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t i = 0; i < ns; i++) {
        if (verify_shape(shapes[i][0], shapes[i][1], 100ULL + i) != 0) return 1;
    }
    printf("PARITY_OK: 0 ULP bit-exact across %zu shapes (C ref == rattle_base == rattle_opt)\n", ns);
    bench(1000, 64, 200);
    bench(1000, 256, 100);
    bench(1000, 768, 40);
    return 0;
}

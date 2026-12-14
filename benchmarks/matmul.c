#include <stdint.h>
#include <stdlib.h>

static uint64_t matmul_sum(const int64_t *a, const int64_t *b, int64_t n) {
    uint64_t acc = 0;
    for (int64_t row = 0; row < n; row++) {
        for (int64_t col = 0; col < n; col++) {
            uint64_t d = 0;
            for (int64_t k = 0; k < n; k++) {
                d += (uint64_t)(a[row * n + k] * b[k * n + col]);
            }
            acc += d;
        }
    }
    return acc;
}

int main(int argc, char **argv) {
    int64_t k = (argc > 1) ? strtoll(argv[1], NULL, 10) : 0;
    const int64_t n = 64;
    const int64_t sz = n * n;
    int64_t *a = (int64_t *)malloc((size_t)sz * sizeof(int64_t));
    int64_t *b = (int64_t *)malloc((size_t)sz * sizeof(int64_t));
    for (int64_t i = 0; i < sz; i++) {
        a[i] = ((i * 7) + (1 + k)) & 63;
        b[i] = ((i * 7) + (5 + k)) & 63;
    }
    uint64_t acc = 0;
    for (int r = 0; r < 25; r++) {
        acc += matmul_sum(a, b, n);
    }
    free(a);
    free(b);
    return (int)(acc & 255);
}

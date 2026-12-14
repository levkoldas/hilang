#include <stdint.h>
#include <stdlib.h>

static uint64_t sum_arr(const uint64_t *a, int64_t n) {
    uint64_t s = 0;
    for (int64_t i = 0; i < n; i++) {
        s += a[i];
    }
    return s;
}

static uint64_t mix_arr(const uint64_t *a, int64_t n) {
    uint64_t m = 0;
    for (int64_t i = 0; i < n; i++) {
        m ^= (a[i] << 3);
    }
    return m;
}

int main(int argc, char **argv) {
    int64_t k = (argc > 1) ? strtoll(argv[1], NULL, 10) : 0;
    if (k < 0) k = 0;
    int64_t n = 8193 + k;
    uint64_t *a = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    for (int64_t i = 0; i < n; i++) {
        a[i] = (uint64_t)(i * 3 + 7);
    }
    uint64_t acc = 0;
    for (int r = 0; r < 1500; r++) {
        acc = (acc + sum_arr(a, n)) ^ mix_arr(a, n);
    }
    free(a);
    return (int)(acc & 255);
}

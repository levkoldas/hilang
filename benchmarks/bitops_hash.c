#include <stdint.h>
#include <stdlib.h>

static int64_t clz64(uint64_t x) {
    return x == 0 ? 64 : (int64_t)__builtin_clzll(x);
}

static int64_t ctz64(uint64_t x) {
    return x == 0 ? 64 : (int64_t)__builtin_ctzll(x);
}

static int64_t step(int64_t h, int64_t i) {
    int64_t x = (int64_t)((uint64_t)h * 6364136223846793005ULL + (uint64_t)(i + 1442695040888963407LL));
    int64_t b = (int64_t)__builtin_popcountll((uint64_t)x) + clz64((uint64_t)x) + ctz64((uint64_t)(x | 1));
    int64_t shifted = x >> 17;
    return (int64_t)((uint64_t)(x ^ shifted) + (uint64_t)(b * 31) + (uint64_t)(i / 10));
}

int main(int argc, char **argv) {
    int64_t k = (argc > 1) ? strtoll(argv[1], NULL, 10) : 0;
    int64_t blks = 1500 + k;
    int64_t h = 123456789 + k;
    for (int64_t blk = 0; blk < blks; blk++) {
        int64_t base = blk * 2000;
        for (int64_t i = base; i < base + 2000; i++) {
            h = step(h, i);
        }
    }
    return (int)(h & 255);
}

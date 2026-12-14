#include <stdint.h>
#include <stdlib.h>

static int64_t steps(int64_t n) {
    int64_t acc = 0;
    while (n > 1) {
        if ((n & 1) == 0) {
            n >>= 1;
        } else {
            n = 3 * n + 1;
        }
        acc++;
    }
    return acc;
}

int main(int argc, char **argv) {
    int64_t k = (argc > 1) ? strtoll(argv[1], NULL, 10) : 0;
    int64_t limit = 60000 + k;
    uint64_t acc = 0;
    for (int64_t i = 1; i <= limit; i++) {
        acc += (uint64_t)steps(i);
    }
    return (int)(acc & 255);
}

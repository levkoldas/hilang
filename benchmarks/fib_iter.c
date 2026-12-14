#include <stdint.h>
#include <stdlib.h>

static int64_t mix(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)((a + b) ^ (a >> 3)) + 1ULL);
}

static int64_t fib(int64_t n, int64_t a, int64_t b) {
    while (n > 0) {
        int64_t next = mix(a, b);
        a = b;
        b = next;
        n--;
    }
    return a;
}

int main(int argc, char **argv) {
    int64_t k = (argc > 1) ? strtoll(argv[1], NULL, 10) : 0;
    int64_t reps = 40000 + k;
    int64_t n = 90 + (k & 7);
    uint64_t acc = 0;
    for (int64_t r = reps; r > 0; r--) {
        acc += (uint64_t)fib(n, r & 15, 1);
    }
    return (int)(acc & 255);
}

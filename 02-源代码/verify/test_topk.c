/* test_topk.c -- exhaustive/property test of the C top-k insertion routine.
 *
 * The top-k merge is the only piece of "algorithmic" state in the kernels, and a
 * bug there silently corrupts recall, so it gets its own unit test:
 *   1. for random streams (with heavy ties) the returned multiset of distances
 *      must equal the multiset of the k smallest distances;
 *   2. returned ids are distinct and carry exactly the returned distance;
 *   3. the array stays sorted ascending.
 * Built by scripts/verify.sh.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../src/kernel.c"   /* topk_t, topk_init, topk_push */

static unsigned long long s = 88172645463325252ULL;
static unsigned rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (unsigned)(s >> 11); }

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(void) {
    int fails = 0, cases = 0;
    for (int trial = 0; trial < 20000; trial++) {
        int m = 1 + (int)(rnd() % 200);          /* stream length */
        int k = 1 + (int)(rnd() % 20);           /* heap size */
        if (k > m) k = m;
        int quant = 1 + (int)(rnd() % 5);        /* 1 => massive ties */
        float *v = (float *)malloc(sizeof(float) * (size_t)m);
        for (int i = 0; i < m; i++)
            v[i] = (float)(rnd() % (unsigned)(quant * 10)) / 7.0f;

        topk_t t; topk_init(&t, k);
        for (int i = 0; i < m; i++) topk_push(&t, v[i], i);

        /* 1 + 2: multiset equality against a brute-force sort */
        float *sorted = (float *)malloc(sizeof(float) * (size_t)m);
        memcpy(sorted, v, sizeof(float) * (size_t)m);
        qsort(sorted, (size_t)m, sizeof(float), cmp_float);

        int bad = 0;
        if (t.k != k) bad = 1;
        for (int i = 0; i < t.k && !bad; i++) {
            if (i && t.d[i] < t.d[i - 1]) bad = 2;                       /* unsorted */
            if (fabsf(t.d[i] - sorted[i]) > 1e-6f) bad = 3;               /* wrong set */
            if (fabsf(v[t.id[i]] - t.d[i]) > 1e-6f) bad = 4;              /* id mismatch */
            for (int j = 0; j < i; j++) if (t.id[j] == t.id[i]) bad = 5;  /* dups */
        }
        /* 3: nothing outside the heap may be strictly smaller than the k-th */
        for (int i = t.k; i < m && !bad; i++)
            if (sorted[i] < t.d[t.k - 1] - 1e-6f) bad = 6;

        if (bad) {
            if (fails < 5) printf("FAIL trial=%d m=%d k=%d code=%d\n", trial, m, k, bad);
            fails++;
        }
        cases++;
        free(sorted);
        free(v);
    }
    printf("[test_topk] %d cases, %d failures\n", cases, fails);
    return fails ? 1 : 0;
}

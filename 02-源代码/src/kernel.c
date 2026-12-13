/* kernel.c -- top-k L2 kNN kernels, pthread parallel, NEON / AVX2 */
#include "knn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>

/* ------------------------------------------------------------------ 0. arch */
#if defined(__aarch64__) || defined(__ARM_NEON)
#  define KNN_NEON 1
#  include <arm_neon.h>
#  define BACKEND "neon"
#  define VL 4
#elif defined(__AVX2__)
#  define KNN_AVX2 1
#  include <immintrin.h>
#  define BACKEND "avx2"
#  define VL 8
#else
#  define BACKEND "scalar"
#  define VL 1
#endif

const char *knn_backend(void) { return BACKEND; }

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* --------------------------------------------------------------- 1. top-k */
typedef struct { float d[KNN_MAXK]; int32_t id[KNN_MAXK]; int k; int kmax; } topk_t;

static inline void topk_init(topk_t *t, int kmax) { t->k = 0; t->kmax = kmax; }

/* insert (dist,id) keeping ascending order; drops the k-th worst */
static inline void topk_push(topk_t *t, float dist, int32_t id) {
    int kk = t->k, i;
    if (kk == t->kmax && dist >= t->d[kk - 1]) return;
    i = (kk < t->kmax) ? kk : kk - 1;
    while (i > 0 && t->d[i - 1] > dist) { t->d[i] = t->d[i - 1]; t->id[i] = t->id[i - 1]; i--; }
    t->d[i] = dist; t->id[i] = id;
    if (kk < t->kmax) t->k = kk + 1;
}

/* ------------------------------------------------------------ 2. kernels */
/* one query against one base vector */
static inline float l2_1_scalar(const float *a, const float *b, int d) {
    float s = 0.f;
    for (int i = 0; i < d; i++) { float t = a[i] - b[i]; s += t * t; }
    return s;
}

#if KNN_NEON
static inline float l2_1_neon(const float *a, const float *b, int d) {
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
    float32x4_t a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t x0 = vsubq_f32(vld1q_f32(a + i),      vld1q_f32(b + i));
        float32x4_t x1 = vsubq_f32(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        float32x4_t x2 = vsubq_f32(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        float32x4_t x3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        a0 = vfmaq_f32(a0, x0, x0); a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2); a3 = vfmaq_f32(a3, x3, x3);
    }
    for (; i + 4 <= d; i += 4) {
        float32x4_t x = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        a0 = vfmaq_f32(a0, x, x);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < d; i++) { float t = a[i] - b[i]; s += t * t; }
    return s;
}
/* 4 queries sharing every base-vector load (register blocking over queries) */
static inline void l2_4_neon(const float *a, const float *const *q, int d, float *out) {
    float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
    float32x4_t s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        float32x4_t x  = vld1q_f32(a + i);
        float32x4_t x2 = vld1q_f32(a + i + 4);
        float32x4_t t0 = vsubq_f32(x,  vld1q_f32(q[0] + i));
        float32x4_t t1 = vsubq_f32(x,  vld1q_f32(q[1] + i));
        float32x4_t t2 = vsubq_f32(x,  vld1q_f32(q[2] + i));
        float32x4_t t3 = vsubq_f32(x,  vld1q_f32(q[3] + i));
        s0 = vfmaq_f32(s0, t0, t0); s1 = vfmaq_f32(s1, t1, t1);
        s2 = vfmaq_f32(s2, t2, t2); s3 = vfmaq_f32(s3, t3, t3);
        t0 = vsubq_f32(x2, vld1q_f32(q[0] + i + 4));
        t1 = vsubq_f32(x2, vld1q_f32(q[1] + i + 4));
        t2 = vsubq_f32(x2, vld1q_f32(q[2] + i + 4));
        t3 = vsubq_f32(x2, vld1q_f32(q[3] + i + 4));
        s0 = vfmaq_f32(s0, t0, t0); s1 = vfmaq_f32(s1, t1, t1);
        s2 = vfmaq_f32(s2, t2, t2); s3 = vfmaq_f32(s3, t3, t3);
    }
    for (; i + 4 <= d; i += 4) {
        float32x4_t x = vld1q_f32(a + i);
        float32x4_t t0 = vsubq_f32(x, vld1q_f32(q[0] + i));
        float32x4_t t1 = vsubq_f32(x, vld1q_f32(q[1] + i));
        float32x4_t t2 = vsubq_f32(x, vld1q_f32(q[2] + i));
        float32x4_t t3 = vsubq_f32(x, vld1q_f32(q[3] + i));
        s0 = vfmaq_f32(s0, t0, t0); s1 = vfmaq_f32(s1, t1, t1);
        s2 = vfmaq_f32(s2, t2, t2); s3 = vfmaq_f32(s3, t3, t3);
    }
    out[0] = vaddvq_f32(s0); out[1] = vaddvq_f32(s1);
    out[2] = vaddvq_f32(s2); out[3] = vaddvq_f32(s3);
    for (; i < d; i++) {
        float x = a[i];
        for (int u = 0; u < 4; u++) { float t = x - q[u][i]; out[u] += t * t; }
    }
}
#elif KNN_AVX2
static inline float l2_1_avx2(const float *a, const float *b, int d) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= d; i += 32) {
        __m256 x0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 x1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 x2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 x3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        a0 = _mm256_fmadd_ps(x0, x0, a0); a1 = _mm256_fmadd_ps(x1, x1, a1);
        a2 = _mm256_fmadd_ps(x2, x2, a2); a3 = _mm256_fmadd_ps(x3, x3, a3);
    }
    for (; i + 8 <= d; i += 8) {
        __m256 x = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        a0 = _mm256_fmadd_ps(x, x, a0);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    float out = _mm_cvtss_f32(r);
    for (; i < d; i++) { float t = a[i] - b[i]; out += t * t; }
    return out;
}
static inline void l2_4_avx2(const float *a, const float *const *q, int d, float *out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 x = _mm256_loadu_ps(a + i);
        __m256 t0 = _mm256_sub_ps(x, _mm256_loadu_ps(q[0] + i));
        __m256 t1 = _mm256_sub_ps(x, _mm256_loadu_ps(q[1] + i));
        __m256 t2 = _mm256_sub_ps(x, _mm256_loadu_ps(q[2] + i));
        __m256 t3 = _mm256_sub_ps(x, _mm256_loadu_ps(q[3] + i));
        s0 = _mm256_fmadd_ps(t0, t0, s0); s1 = _mm256_fmadd_ps(t1, t1, s1);
        s2 = _mm256_fmadd_ps(t2, t2, s2); s3 = _mm256_fmadd_ps(t3, t3, s3);
    }
    {
        __m128 lo, hi, r;
        float tmp[4];
        __m256 ss[4] = { s0, s1, s2, s3 };
        for (int u = 0; u < 4; u++) {
            lo = _mm256_castps256_ps128(ss[u]); hi = _mm256_extractf128_ps(ss[u], 1);
            r = _mm_add_ps(lo, hi); r = _mm_add_ps(r, _mm_movehl_ps(r, r));
            r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1)); tmp[u] = _mm_cvtss_f32(r);
        }
        for (int u = 0; u < 4; u++) out[u] = tmp[u];
    }
    for (int i2 = i; i2 < d; i2++) {
        float x = a[i2];
        for (int u = 0; u < 4; u++) { float t = x - q[u][i2]; out[u] += t * t; }
    }
}
#endif

static inline void l2_4_scalar(const float *a, const float *const *q, int d, float *out) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int i = 0; i < d; i++) {
        float x = a[i], t;
        t = x - q[0][i]; s0 += t * t;
        t = x - q[1][i]; s1 += t * t;
        t = x - q[2][i]; s2 += t * t;
        t = x - q[3][i]; s3 += t * t;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}

/* vector-dispatch: one query */
static inline float l2_1(const float *a, const float *b, int d) {
#if KNN_NEON
    return l2_1_neon(a, b, d);
#elif KNN_AVX2
    return l2_1_avx2(a, b, d);
#else
    return l2_1_scalar(a, b, d);
#endif
}
/* vector-dispatch: four queries */
static inline void l2_4(const float *a, const float *const *q, int d, float *out) {
#if KNN_NEON
    l2_4_neon(a, q, d, out);
#elif KNN_AVX2
    l2_4_avx2(a, q, d, out);
#else
    l2_4_scalar(a, q, d, out);
#endif
}

/* ------------------------------------------------- 2b. int8 kernels (SQ8) */
/* Symmetric per-vector quantisation:  code = round(x / s), s = max|x| / 127.
 * The codes are used only to *rank* candidates; the returned distances are
 * recomputed in float32 for the best `rerank` candidates (see ivf8_one).      */
static inline int32_t dot_i8_scalar(const int8_t *a, const int8_t *b, int d) {
    int32_t s = 0;
    for (int i = 0; i < d; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

#if KNN_NEON
#  if defined(__ARM_FEATURE_DOTPROD)
#    define KNN_I8_BACKEND "neon-dotprod"
static inline int32_t dot_i8_neon(const int8_t *a, const int8_t *b, int d) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 32 <= d; i += 32) {
        a0 = vdotq_s32(a0, vld1q_s8(a + i),      vld1q_s8(b + i));
        a1 = vdotq_s32(a1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    for (; i + 16 <= d; i += 16)
        a0 = vdotq_s32(a0, vld1q_s8(a + i), vld1q_s8(b + i));
    int32_t s = vaddvq_s32(vaddq_s32(a0, a1));
    for (; i < d; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#  else
#    define KNN_I8_BACKEND "neon-widen"
static inline int32_t dot_i8_neon(const int8_t *a, const int8_t *b, int d) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        int8x16_t av = vld1q_s8(a + i), bv = vld1q_s8(b + i);
        a0 = vpadalq_s16(a0, vmull_s8(vget_low_s8(av),  vget_low_s8(bv)));
        a1 = vpadalq_s16(a1, vmull_s8(vget_high_s8(av), vget_high_s8(bv)));
    }
    int32_t s = vaddvq_s32(vaddq_s32(a0, a1));
    for (; i < d; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#  endif
#elif KNN_AVX2
#  define KNN_I8_BACKEND "avx2"
static inline int32_t dot_i8_avx2(const int8_t *a, const int8_t *b, int d) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256i av = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + i)));
        __m256i bv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(av, bv));
    }
    __m128i lo = _mm256_castsi256_si128(acc), hi = _mm256_extracti128_si256(acc, 1);
    __m128i r = _mm_add_epi32(lo, hi);
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    int32_t s = _mm_cvtsi128_si32(r);
    for (; i < d; i++) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
#else
#  define KNN_I8_BACKEND "scalar"
#endif

static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int d) {
#if KNN_NEON
    return dot_i8_neon(a, b, d);
#elif KNN_AVX2
    return dot_i8_avx2(a, b, d);
#else
    return dot_i8_scalar(a, b, d);
#endif
}

const char *knn_i8_backend(void) { return KNN_I8_BACKEND; }

/* quantise a float vector into `out`; returns sum(code^2) and the scale */
static inline int32_t quant_i8(const float *x, int8_t *out, int d, float *scale) {
    float mx = 0.f;
    for (int i = 0; i < d; i++) {
        float a = fabsf(x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.f)) {
        memset(out, 0, (size_t)d);
        *scale = 0.f;
        return 0;
    }
    const float s = mx / 127.0f, inv = 1.0f / s;
    int32_t sq = 0;
    for (int i = 0; i < d; i++) {
        long v = lrintf(x[i] * inv);
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        out[i] = (int8_t)v;
        sq += (int32_t)(v * v);
    }
    *scale = s;
    return sq;
}

/* ------------------------------------------------------- 3. worker struct */
typedef struct {
    const knn_cfg *cfg;
    const float   *queries;
    int            q0, q1;        /* [q0, q1) */
    float         *out_dist;
    int32_t       *out_ids;
    int            mode;
    double        *lat_ms;         /* out: nq entries */
    /* out */
    long long      dist_comps;
    long long      rows_stream;
    long long      rerank_rows;
    long long      lists_pruned;
    long long      pq_pruned;
} worker_arg;

/* ---- mode 0/1: one query at a time ---- */
static void scan_one(const knn_cfg *c, const float *q, float *od, int32_t *oi,
                     long long *comps, int use_simd) {
    topk_t t; topk_init(&t, c->k);
    const int d = c->d;
    if (use_simd) {
        for (int r = 0; r < c->n; r++)
            topk_push(&t, l2_1(c->base + (size_t)r * d, q, d), r);
    } else {
        for (int r = 0; r < c->n; r++)
            topk_push(&t, l2_1_scalar(c->base + (size_t)r * d, q, d), r);
    }
    for (int i = 0; i < t.k; i++) { od[i] = t.d[i]; oi[i] = t.id[i]; }
    *comps += c->n;
}

/* ---- mode 2: QB queries share every base-vector load ---- */
static void scan_batch(const knn_cfg *c, const float *const *qp, int nq_b, int base_q,
                       float *out_dist, int32_t *out_ids, long long *comps, long long *rows) {
    int qb = nq_b;                    /* 1..4 */
    const int d = c->d, k = c->k, n = c->n;
    topk_t t[4];
    float dist[4];
    for (int u = 0; u < qb; u++) topk_init(&t[u], k);

    if (qb == 4) {
        for (int r = 0; r < n; r++) {
            const float *a = c->base + (size_t)r * d;
            l2_4(a, qp, d, dist);
            for (int u = 0; u < 4; u++) topk_push(&t[u], dist[u], r);
        }
    } else {
        for (int r = 0; r < n; r++) {
            const float *a = c->base + (size_t)r * d;
            for (int u = 0; u < qb; u++) {
                float s;
#if KNN_NEON || KNN_AVX2
                s = l2_1(a, qp[u], d);
#else
                s = l2_1_scalar(a, qp[u], d);
#endif
                topk_push(&t[u], s, r);
            }
        }
    }
    for (int u = 0; u < qb; u++) {
        for (int i = 0; i < t[u].k; i++) {
            out_dist[(size_t)(base_q + u) * k + i] = t[u].d[i];
            out_ids [(size_t)(base_q + u) * k + i] = t[u].id[i];
        }
    }
    *comps += (long long)n * qb;
    *rows  += (long long)n;
}

/* ---- mode 3/4: IVF ---- */
/* pick the `nprobe` nearest centroids, ascending by distance */
static inline int probe_lists(const knn_cfg *c, const float *q,
                              int *best_c, float *best_d) {
    const int nprobe = c->nprobe > 0 ? c->nprobe : 1;
    const int d = c->d;
    int nb = 0;
    for (int cc = 0; cc < c->nlists; cc++) {
        float dd = l2_1(c->centroids + (size_t)cc * d, q, d);
        if (nb < nprobe) {
            int i = nb;
            while (i > 0 && best_d[i - 1] > dd) { best_d[i] = best_d[i - 1]; best_c[i] = best_c[i - 1]; i--; }
            best_d[i] = dd; best_c[i] = cc; nb++;
        } else if (dd < best_d[nb - 1]) {
            int i = nb - 1;
            while (i > 0 && best_d[i - 1] > dd) { best_d[i] = best_d[i - 1]; best_c[i] = best_c[i - 1]; i--; }
            best_d[i] = dd; best_c[i] = cc;
        }
    }
    return nb;
}

/* exact early termination, no recall loss:
 *   for any x in list L:  ||q-x|| >= ||q-c_L|| - r_L
 * lists are visited in increasing ||q-c_L||, so once this lower bound exceeds
 * the current k-th distance, every remaining list can be skipped as well.     */
static inline int prune_bound(const knn_cfg *c, float dc, int cc, float kth, float margin) {
    float rl = c->radius[cc];
    float lb = sqrtf(dc) - rl;
    lb = lb > 0.f ? lb * lb : 0.f;
    return lb >= kth * (1.f + margin);
}

static void ivf_one(const knn_cfg *c, const float *q, float *od, int32_t *oi,
                    long long *comps, long long *rows, long long *pruned) {
    const int d = c->d;
    int    best_c[64];
    float  best_d[64];
    const int nb = probe_lists(c, q, best_c, best_d);
    topk_t t; topk_init(&t, c->k);
    for (int p = 0; p < nb; p++) {
        int cc = best_c[p];
        if (c->early_term && c->radius && t.k == c->k &&
            prune_bound(c, best_d[p], cc, t.d[c->k - 1], 0.f)) {
            *pruned += (long long)(nb - p);
            break;
        }
        int64_t s = c->offsets[cc], e = c->offsets[cc + 1];
        for (int64_t i = s; i < e; i++) {
            const float *row = c->indirect ? (c->base + (size_t)c->ids[i] * d)
                                           : (c->list_vec + (size_t)i * d);
            float dd = l2_1(row, q, d);
            topk_push(&t, dd, c->ids[i]);
        }
        *comps += (long long)(e - s);
        *rows  += (long long)(e - s);
    }
    for (int i = 0; i < t.k; i++) { od[i] = t.d[i]; oi[i] = t.id[i]; }
}

/* ---- mode 4: IVF with int8 lists + float32 rerank ----
 * Stage 1 ranks rows by  s_b^2*|qb|^2 + s_q^2*|qq|^2 - 2*s_b*s_q*(qb.qq),
 * which needs only d bytes of traffic per row instead of 4*d.
 * Stage 2 recomputes the exact float32 distance for the `rerank` survivors,
 * which restores the ordering (and the reported distances).                  */
static void ivf8_one(const knn_cfg *c, const float *q, float *od, int32_t *oi,
                     long long *comps, long long *rows, long long *rr,
                     long long *pruned) {
    const int d = c->d;
    int    best_c[64];
    float  best_d[64];
    const int nb = probe_lists(c, q, best_c, best_d);

    int8_t qbuf[4096];
    if (d > (int)sizeof(qbuf)) { fprintf(stderr, "ivf8: d too large\n"); exit(2); }
    float s_q = 0.f;
    int32_t qsq = quant_i8(q, qbuf, d, &s_q);
    const float qconst = s_q * s_q * (float)qsq;

    int R = c->rerank > 0 ? c->rerank : 64;
    if (R < c->k) R = c->k;
    if (R > KNN_MAXK) R = KNN_MAXK;

    topk_t cand; topk_init(&cand, R);
    int p_end = nb;
    if (c->adapt > 0.f) {
        const float r1 = sqrtf(best_d[0]);
        int pmin = c->nprobe_min > 0 ? c->nprobe_min : 1;
        if (pmin > nb) pmin = nb;
        for (int p = pmin; p < nb; p++)
            if (sqrtf(best_d[p]) > c->adapt * r1) { p_end = p; break; }
        *pruned += (long long)(nb - p_end);
    }
    for (int p = 0; p < p_end; p++) {
        int cc = best_c[p];
        if (c->early_term && c->radius && cand.k == R &&
            prune_bound(c, best_d[p], cc, cand.d[R - 1], 0.02f)) {
            *pruned += (long long)(nb - p);
            break;
        }
        int64_t s = c->offsets[cc], e = c->offsets[cc + 1];
        const int8_t *row8 = c->list_i8 + (size_t)s * d;
        const float  *s2   = c->list_s2 + s;
        const float  *sc   = c->list_s + s;
        const int32_t *ids = c->ids + s;
        for (int64_t i = 0; i < e - s; i++) {
            int32_t dot = dot_i8(row8 + (size_t)i * d, qbuf, d);
            float approx = s2[i] - 2.f * sc[i] * s_q * (float)dot + qconst;
            topk_push(&cand, approx, ids[i]);
        }
        *comps += (long long)(e - s);
        *rows  += (long long)(e - s);
    }

    topk_t t; topk_init(&t, c->k);
    for (int i = 0; i < cand.k; i++) {
        int32_t id = cand.id[i];
        topk_push(&t, l2_1(c->base + (size_t)id * d, q, d), id);
    }
    *rr += (long long)cand.k;
    for (int i = 0; i < t.k; i++) { od[i] = t.d[i]; oi[i] = t.id[i]; }
}

/* ---- mode 5: IVF with product-quantised lists (ADC) ----
 * Two scoring modes share one scan loop:
 *
 *   residual codes (pq_s2 != NULL, the default):
 *       ||q-x||^2 = ||q||^2 - 2 q.c_L - 2 <q, r_hat> + ||x||^2
 *     The LUT holds  -2<q_m, cb[m][k]>  and is built from the query alone, so it
 *     costs one pass over the codebook (m*ksub*ds MACs) per query, independent
 *     of nprobe.  ||x||^2 comes from a per-row float, which keeps the scores of
 *     different lists comparable.  Residuals are ~20x smaller than the vectors,
 *     so 8-bit codes reconstruct them accurately.
 *
 *   raw codes (pq_s2 == NULL):  LUT[m][k] = ||q_m - cb[m][k]||^2, score = sum.
 *
 * A row is described by m bytes instead of 4*d (16 B vs 512 B for d=128, m=16).
 * Subspaces are visited in decreasing spread, and each LUT row is shifted so
 * every entry is >= 0.  The running partial sum is therefore a valid lower
 * bound on the final score and grows as fast as possible; once it passes the
 * current R-th best the remaining codes are never touched.  R survivors are
 * re-scored with the exact float32 distance, so the reported distances and the
 * final top-k ordering are exact.
 */
static void pq_one(const knn_cfg *c, const float *q, float *od, int32_t *oi,
                   long long *comps, long long *rows, long long *rr,
                   long long *pruned) {
    const int d = c->d, M = c->pq_m, ks = c->pq_ksub, ds = c->pq_ds;
    const int residual = c->pq_s2 != NULL;
    int    best_c[64];
    float  best_d[64];
    const int nb = probe_lists(c, q, best_c, best_d);

    float lut[32 * 256];
    float spread[32];
    int   order[32];

    float qnorm = 0.f;
    if (residual) for (int t = 0; t < d; t++) qnorm += q[t] * q[t];

    float shift_total = 0.f;
    for (int m = 0; m < M; m++) {
        const float *qm = q + (size_t)m * ds;
        const float *cm = c->pq_cb + (size_t)m * ks * ds;
        float mn = 1e30f;
        for (int j = 0; j < ks; j++) {
            const float *cj = cm + (size_t)j * ds;
            float acc = 0.f;
            if (residual) {
                float dot = 0.f;
                for (int t = 0; t < ds; t++) dot += qm[t] * cj[t];
                acc = -2.f * dot;
            } else {
                for (int t = 0; t < ds; t++) { float df = qm[t] - cj[t]; acc += df * df; }
            }
            lut[m * ks + j] = acc;
            if (acc < mn) mn = acc;
        }
        if (residual) {                       /* make every entry >= 0 */
            for (int j = 0; j < ks; j++) lut[m * ks + j] -= mn;
            shift_total += mn;
        }
        float mx = -1e30f, lo = 1e30f;
        for (int j = 0; j < ks; j++) {
            float v = lut[m * ks + j];
            if (v > mx) mx = v;
            if (v < lo) lo = v;
        }
        spread[m] = mx - lo;
        order[m] = m;
    }
    for (int i = 1; i < M; i++) {             /* decreasing spread */
        int v = order[i], j = i - 1;
        while (j >= 0 && spread[order[j]] < spread[v]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = v;
    }

    int R = c->rerank > 0 ? c->rerank : 64;
    if (R < c->k) R = c->k;
    if (R > KNN_MAXK) R = KNN_MAXK;

    /* per-group pointers: lp[g] is the LUT of the g-th subspace in visit order */
    const float *lp[32];
    int          ord[32];
    for (int g = 0; g < M; g++) { ord[g] = order[g]; lp[g] = lut + (size_t)order[g] * ks; }

    topk_t cand; topk_init(&cand, R);
    const int groups = c->pq_partial ? (M & ~3) : 0;

    int p_end = nb;
    if (c->adapt > 0.f) {
        const float r1 = sqrtf(best_d[0]);
        int pmin = c->nprobe_min > 0 ? c->nprobe_min : 1;
        if (pmin > nb) pmin = nb;
        for (int p = pmin; p < nb; p++)
            if (sqrtf(best_d[p]) > c->adapt * r1) { p_end = p; break; }
        *pruned += (long long)(nb - p_end);
    }

    for (int p = 0; p < p_end; p++) {
        const int cc = best_c[p];
        const int64_t s = c->offsets[cc], e = c->offsets[cc + 1];
        const uint8_t *codes = c->pq_codes + (size_t)s * M;
        const int32_t *ids   = c->ids + s;
        const float   *s2    = residual ? c->pq_s2 + s : NULL;

        float cst = shift_total;
        if (residual) {
            const float *cl = c->centroids + (size_t)cc * d;
            float dot = 0.f;
            for (int t = 0; t < d; t++) dot += q[t] * cl[t];
            cst += qnorm - 2.f * dot;
        }

        for (int64_t i = 0; i < e - s; i++) {
            const uint8_t *cd = codes + (size_t)i * M;
            const float base = s2 ? cst + s2[i] : cst;
            float acc = 0.f;
            int cut = 0;
            if (groups && cand.k == R) {
                const float thr = cand.d[R - 1] - base;
                if (thr < 0.f) {
                    cut = 1;
                } else {
                    /* four independent accumulators: the four table lookups of a
                       group issue in parallel instead of extending one dependency
                       chain, which is what limits this loop on a wide core */
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    int g = 0;
                    for (; g < groups; g += 4) {
                        const float *l0 = lp[g], *l1 = lp[g + 1];
                        const float *l2 = lp[g + 2], *l3 = lp[g + 3];
                        a0 += l0[cd[ord[g]]];
                        a1 += l1[cd[ord[g + 1]]];
                        a2 += l2[cd[ord[g + 2]]];
                        a3 += l3[cd[ord[g + 3]]];
                        if ((a0 + a1) + (a2 + a3) > thr) { cut = 1; break; }
                    }
                    acc = (a0 + a1) + (a2 + a3);
                    if (!cut) for (; g < M; g++) acc += lp[g][cd[ord[g]]];
                }
            } else {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                int m = 0;
                for (; m + 4 <= M; m += 4) {
                    a0 += lut[m * ks + cd[m]];
                    a1 += lut[(m + 1) * ks + cd[m + 1]];
                    a2 += lut[(m + 2) * ks + cd[m + 2]];
                    a3 += lut[(m + 3) * ks + cd[m + 3]];
                }
                acc = (a0 + a1) + (a2 + a3);
                for (; m < M; m++) acc += lut[m * ks + cd[m]];
            }
            if (cut) { (*pruned)++; continue; }
            topk_push(&cand, base + acc, ids[i]);
        }
        *comps += (long long)(e - s);
        *rows  += (long long)(e - s);
    }

    topk_t t; topk_init(&t, c->k);
    for (int i = 0; i < cand.k; i++) {
        int32_t id = cand.id[i];
        topk_push(&t, l2_1(c->base + (size_t)id * d, q, d), id);
    }
    *rr += (long long)cand.k;
    for (int i = 0; i < t.k; i++) { od[i] = t.d[i]; oi[i] = t.id[i]; }
}

/* -------------------------------------------------------- 4. thread body */
static void *worker(void *p) {
    worker_arg *w = (worker_arg *)p;
    const knn_cfg *c = w->cfg;
    const int k = c->k;

    if (w->mode == MODE_SIMD_BATCH) {
        int qb = c->qb < 1 ? 1 : (c->qb > 4 ? 4 : c->qb);
        int q = w->q0;
        const float *qp[4];
        while (q < w->q1) {
            int nq_b = (q + qb <= w->q1) ? qb : (w->q1 - q);
            for (int u = 0; u < nq_b; u++) qp[u] = w->queries + (size_t)(q + u) * c->d;
            scan_batch(c, qp, nq_b, q, w->out_dist, w->out_ids, &w->dist_comps, &w->rows_stream);
            q += nq_b;
        }
        return NULL;
    }

    for (int q = w->q0; q < w->q1; q++) {
        const float *qq = w->queries + (size_t)q * c->d;
        float   *od = w->out_dist + (size_t)q * k;
        int32_t *oi = w->out_ids + (size_t)q * k;
        double t0 = now_ms();
        if (w->mode == MODE_IVFPQ)
            pq_one(c, qq, od, oi, &w->dist_comps, &w->rows_stream,
                   &w->rerank_rows, &w->pq_pruned);
        else if (w->mode == MODE_IVF8)
            ivf8_one(c, qq, od, oi, &w->dist_comps, &w->rows_stream,
                     &w->rerank_rows, &w->lists_pruned);
        else if (w->mode == MODE_IVF)
            ivf_one(c, qq, od, oi, &w->dist_comps, &w->rows_stream, &w->lists_pruned);
        else if (w->mode == MODE_SIMD) scan_one(c, qq, od, oi, &w->dist_comps, 1);
        else                          scan_one(c, qq, od, oi, &w->dist_comps, 0);
        w->lat_ms[q] = now_ms() - t0;
    }
    return NULL;
}

/* specific worker for batch mode needs latency too: wrap calls */
typedef struct {
    worker_arg base;
    double *lat_ms;
    double  batch_ms;
} batch_arg;

static void *worker_batch(void *p) {
    batch_arg *b = (batch_arg *)p;
    worker_arg *w = &b->base;
    const knn_cfg *c = w->cfg;
    int qb = c->qb < 1 ? 1 : (c->qb > 4 ? 4 : c->qb);
    int q = w->q0;
    const float *qp[4];
    while (q < w->q1) {
        int nq_b = (q + qb <= w->q1) ? qb : (w->q1 - q);
        for (int u = 0; u < nq_b; u++) qp[u] = w->queries + (size_t)(q + u) * c->d;
        double t0 = now_ms();
        scan_batch(c, qp, nq_b, q, w->out_dist, w->out_ids, &w->dist_comps, &w->rows_stream);
        double dt = now_ms() - t0;
        for (int u = 0; u < nq_b; u++) b->lat_ms[q + u] = dt / nq_b;
        q += nq_b;
    }
    return NULL;
}

/* ------------------------------------------------------------ 5. driver */
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int knn_search(const knn_cfg *cfg, const float *queries, int nq,
               float *out_dist, int32_t *out_ids, knn_stats *st, int mode) {
    int T = cfg->threads < 1 ? 1 : cfg->threads;
    if (T > nq) T = nq;
    pthread_t th[64];
    worker_arg args[64];
    batch_arg  bargs[64];
    double *lat = (double *)malloc(sizeof(double) * (size_t)nq);
    if (!lat) return -1;

    /* contiguous, balanced query ranges */
    int chunk = (nq + T - 1) / T;
    int started = 0;

    for (int i = 0; i < T; i++) {
        int q0 = i * chunk;
        int q1 = (q0 + chunk > nq) ? nq : q0 + chunk;
        if (q0 >= q1) break;
        if (mode == MODE_SIMD_BATCH) {
            memset(&bargs[i], 0, sizeof(bargs[i]));
            bargs[i].base.cfg = cfg;      bargs[i].base.queries = queries;
            bargs[i].base.q0 = q0;        bargs[i].base.q1 = q1;
            bargs[i].base.out_dist = out_dist; bargs[i].base.out_ids = out_ids;
            bargs[i].base.mode = mode;    bargs[i].lat_ms = lat;
            if (pthread_create(&th[i], NULL, worker_batch, &bargs[i]) != 0) return -2;
        } else {
            memset(&args[i], 0, sizeof(args[i]));
            args[i].cfg = cfg;       args[i].queries = queries;
            args[i].q0 = q0;         args[i].q1 = q1;
            args[i].out_dist = out_dist; args[i].out_ids = out_ids;
            args[i].mode = mode;
            args[i].lat_ms = lat;
            if (pthread_create(&th[i], NULL, worker, &args[i]) != 0) return -2;
        }
        started++;
    }

    st->dist_comps = 0;
    st->rows_stream = 0;
    st->rerank_rows = 0;
    st->lists_pruned = 0;
    st->pq_pruned = 0;
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < started; i++) {
        if (mode == MODE_SIMD_BATCH) {
            st->dist_comps  += bargs[i].base.dist_comps;
            st->rows_stream += bargs[i].base.rows_stream;
        } else {
            st->dist_comps   += args[i].dist_comps;
            st->rows_stream  += args[i].rows_stream;
            st->rerank_rows  += args[i].rerank_rows;
            st->lists_pruned += args[i].lists_pruned;
            st->pq_pruned    += args[i].pq_pruned;
        }
    }
    /* exact-scan modes fetch one row per evaluation; batching amortises */
    if (mode != MODE_IVF && mode != MODE_IVF8 && mode != MODE_IVFPQ &&
        mode != MODE_SIMD_BATCH)
        st->rows_stream = st->dist_comps;

    st->lat_ms = lat;
    if (mode == MODE_IVFPQ) {
        /* pq_m code bytes per row, plus the float32 rerank rows */
        st->scan_bytes   = (double)st->dist_comps  * cfg->pq_m
                         + (double)st->rerank_rows * cfg->d * 4.0;
        st->stream_bytes = (double)st->rows_stream * cfg->pq_m
                         + (double)st->rerank_rows * cfg->d * 4.0;
    } else if (mode == MODE_IVF8) {
        /* int8 codes: d bytes per row, plus the float32 rerank rows */
        st->scan_bytes   = (double)st->dist_comps  * cfg->d * 1.0
                         + (double)st->rerank_rows * cfg->d * 4.0;
        st->stream_bytes = (double)st->rows_stream * cfg->d * 1.0
                         + (double)st->rerank_rows * cfg->d * 4.0;
    } else {
        st->scan_bytes   = (double)st->dist_comps  * cfg->d * 4.0;
        st->stream_bytes = (double)st->rows_stream * cfg->d * 4.0;
    }
    return 0;
}

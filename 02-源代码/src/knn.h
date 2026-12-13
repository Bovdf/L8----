/* knn.h -- top-k L2 nearest neighbour search kernels (exact scan + IVF)
 *
 * Layout assumptions:
 *   base[i*d + j]  : base vector i, dimension j   (row-major / AoS, float32)
 *   queries[q*d+j] : query vector q
 * All distances are *squared* L2 distances (float32 accumulation).
 *
 * v2 adds two layers on top of the exact / IVF scan:
 *   MODE_IVF8 : symmetric per-vector int8 quantisation of the inverted lists,
 *               scanned with an int8 dot product, then a float32 rerank of the
 *               best `rerank` candidates (bandwidth 4x lower).
 *   early termination (--early-term 1): per-list radius bound from the triangle
 *               inequality; lists that provably cannot enter the top-k are
 *               skipped (exact, no recall loss).
 */
#ifndef KNN_H
#define KNN_H

#include <stdint.h>

#define KNN_MAXK 128

enum knn_mode {
    MODE_SCALAR     = 0,  /* 1 query, scalar loop                        */
    MODE_SIMD       = 1,  /* 1 query, SIMD (NEON/AVX2) + 4 accumulators   */
    MODE_SIMD_BATCH = 2,  /* QB queries share every base-vector load      */
    MODE_IVF        = 3,  /* IVF inverted lists (SIMD scan, nprobe lists) */
    MODE_IVF8       = 4,  /* IVF + int8 lists + float32 rerank            */
    MODE_IVFPQ      = 5   /* IVF + product quantisation (ADC) + rerank    */
};

typedef struct {
    const float   *base;     /* n*d, row-major                                   */
    int            n;
    int            d;
    int            k;
    int            threads;
    int            qb;       /* queries per batch, MODE_SIMD_BATCH only          */
    /* IVF (MODEs 3/4); ignored otherwise */
    const float   *list_vec; /* reordered base, same total size as base          */
    const int32_t *ids;      /* original ids of reordered vectors                */
    const int64_t *offsets;  /* nlists+1 prefix sums of list lengths             */
    const float   *centroids;
    int            nlists;
    int            nprobe;
    int            indirect;  /* 1: lists hold ids into `base` (no reordering) */
    /* MODE_IVF8 extras: int8 codes in the *reordered* order */
    const int8_t  *list_i8;   /* n*d int8 codes                                  */
    const float   *list_s2;   /* n: s_b^2 * sum(q_b^2), folded once per row      */
    const float   *list_s;    /* n: per-vector scale s_b                         */
    int            rerank;    /* candidates kept by the int8 stage (<= 128)      */
    /* MODE_IVFPQ extras: product-quantised codes, also in reordered order */
    const uint8_t *pq_codes;  /* n * pq_m uint8 codes                            */
    const float   *pq_cb;     /* pq_m * pq_ksub * pq_ds float32 centroids         */
    int            pq_m;      /* number of subspaces (<= 32)                     */
    int            pq_ksub;   /* centroids per subspace (powers of two)          */
    int            pq_ds;     /* d / pq_m                                        */
    int            pq_partial;/* 1: stop a candidate once its partial sum > kth  */
    const float   *pq_s2;     /* n: ||x||^2 per row; non-NULL => codes are residual */
    /* query-adaptive probing budget (MODEs 3/4/5): scan lists while
       sqrt(d_L) <= adapt * sqrt(d_first), but never fewer than nprobe_min. */
    float          adapt;     /* 0 = disabled (fixed nprobe)                    */
    int            nprobe_min;
    /* exact IVF pruning (MODEs 3/4) */
    const float   *radius;    /* nlists: max distance centroid -> member         */
    int            early_term;/* 1: skip lists that cannot enter the top-k       */
} knn_cfg;

typedef struct {
    double     *lat_ms;     /* nq entries, per-query wall clock              */
    long long   dist_comps;  /* # of distance evaluations                     */
    long long   rows_stream; /* # of base rows actually fetched into cache    */
    long long   rerank_rows; /* # of float32 rows re-scored in the rerank     */
    double      scan_bytes;  /* logical bytes (4 or 1 per element)            */
    double      stream_bytes;/* actual bytes streamed from DRAM              */
    long long   lists_pruned;/* IVF lists skipped by early termination        */
    long long   pq_pruned;   /* candidates dropped by the subspace bound      */
} knn_stats;

int  knn_search(const knn_cfg *cfg, const float *queries, int nq,
                float *out_dist, int32_t *out_ids, knn_stats *st, int mode);

const char *knn_backend(void);   /* "neon" / "avx2" / "scalar" */
const char *knn_i8_backend(void);/* "neon-dotprod" / "neon-widen" / "scalar" */

#endif

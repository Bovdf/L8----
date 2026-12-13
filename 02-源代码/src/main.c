/* main.c -- CLI benchmark driver for the kNN kernels
 *
 * Reads raw little-endian binary files, runs the selected search mode,
 * writes one JSON record with timing / traffic statistics.
 */
#include "knn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <sys/resource.h>

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(2); }

static void *xaligned(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 128, bytes ? bytes : 128) != 0) die("posix_memalign failed");
    return p;
}

static float *read_f32(const char *path, size_t expect) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(3); }
    float *p = (float *)xaligned(expect * sizeof(float));
    size_t got = fread(p, sizeof(float), expect, f);
    if (got != expect) {
        fprintf(stderr, "short read %s: %zu of %zu floats\n", path, got, expect);
        exit(3);
    }
    fclose(f);
    return p;
}

static void *read_blob(const char *path, size_t expect_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(3); }
    void *p = xaligned(expect_bytes);
    size_t got = fread(p, 1, expect_bytes, f);
    if (got != expect_bytes) {
        fprintf(stderr, "short read %s: %zu of %zu bytes\n", path, got, expect_bytes);
        exit(3);
    }
    fclose(f);
    return p;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double pct(const double *v, int n, double p) {
    if (n <= 0) return 0.0;
    int i = (int)(p * (n - 1) + 0.5);
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return v[i];
}

static const char *arg_val(int argc, char **argv, const char *key, const char *def) {
    for (int i = 1; i < argc - 1; i++) if (!strcmp(argv[i], key)) return argv[i + 1];
    return def;
}
static long arg_long(int argc, char **argv, const char *key, long def) {
    const char *v = arg_val(argc, argv, key, NULL);
    return v ? strtol(v, NULL, 10) : def;
}

int main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        fprintf(stderr,
          "usage: knn_cli --mode scalar|simd|batch|ivf|ivf8|ivfpq --base F --n N --d D\n"
          "                --query F --nq Q --k K [--threads T] [--qb B] [--reps R]\n"
          "                [--list-vec F --ids F --offsets F --centroids F\n"
          "                 --nlists L --nprobe P [--adapt A --nprobe-min M]\n"
          "                 [--early-term 1 --radius F]\n"
          "                 [--list-i8 F --list-s2 F --list-scale F --rerank R]\n"
          "                 [--pq-codes F --pq-codebook F --pq-m M --pq-s2 F --pq-partial 1]]\n"
          "                [--out result.json]\n");
        return 1;
    }
    const char *mode_s = arg_val(argc, argv, "--mode", "simd");
    const char *basef  = arg_val(argc, argv, "--base", NULL);
    const char *queryf = arg_val(argc, argv, "--query", NULL);
    int n = (int)arg_long(argc, argv, "--n", 0);
    int d = (int)arg_long(argc, argv, "--d", 0);
    int nq = (int)arg_long(argc, argv, "--nq", 0);
    int k  = (int)arg_long(argc, argv, "--k", 10);
    int threads = (int)arg_long(argc, argv, "--threads", 1);
    int qb = (int)arg_long(argc, argv, "--qb", 4);
    int reps = (int)arg_long(argc, argv, "--reps", 3);
    if (!basef || !queryf || n <= 0 || d <= 0 || nq <= 0) die("missing --base/--query/--n/--d/--nq");
    if (k < 1 || k > KNN_MAXK) die("k out of range");

    int  mode = -1;
    if      (!strcmp(mode_s, "scalar")) mode = MODE_SCALAR;
    else if (!strcmp(mode_s, "simd"))   mode = MODE_SIMD;
    else if (!strcmp(mode_s, "batch"))  mode = MODE_SIMD_BATCH;
    else if (!strcmp(mode_s, "ivf"))    mode = MODE_IVF;
    else if (!strcmp(mode_s, "ivf8"))   mode = MODE_IVF8;
    else if (!strcmp(mode_s, "ivfpq"))  mode = MODE_IVFPQ;
    else die("unknown --mode");

    knn_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.base = read_f32(basef, (size_t)n * d);
    cfg.n = n; cfg.d = d; cfg.k = k; cfg.threads = threads; cfg.qb = qb;

    float *Q = read_f32(queryf, (size_t)nq * d);

    if (mode == MODE_IVF || mode == MODE_IVF8 || mode == MODE_IVFPQ) {
        const char *lv = arg_val(argc, argv, "--list-vec", NULL);
        const char *idf = arg_val(argc, argv, "--ids", NULL);
        const char *of = arg_val(argc, argv, "--offsets", NULL);
        const char *cf = arg_val(argc, argv, "--centroids", NULL);
        int nl = (int)arg_long(argc, argv, "--nlists", 0);
        if (!idf || !of || !cf || nl <= 0) die("ivf needs --ids/--offsets/--centroids/--nlists");
        cfg.indirect = (int)arg_long(argc, argv, "--indirect", 0);
        if (mode == MODE_IVF && !lv && !cfg.indirect)
            die("ivf needs --list-vec (or --indirect 1)");
        cfg.list_vec  = (lv && !cfg.indirect && mode != MODE_IVFPQ)
                        ? read_f32(lv, (size_t)n * d) : NULL;
        cfg.ids       = (const int32_t *)read_blob(idf, (size_t)n * 4);
        cfg.offsets   = (const int64_t *)read_blob(of, (size_t)(nl + 1) * 8);
        cfg.centroids = read_f32(cf, (size_t)nl * d);
        cfg.nlists = nl;
        cfg.nprobe = (int)arg_long(argc, argv, "--nprobe", 1);
        cfg.adapt = (float)atof(arg_val(argc, argv, "--adapt", "0"));
        cfg.nprobe_min = (int)arg_long(argc, argv, "--nprobe-min", 0);
        if (cfg.nprobe < 1) cfg.nprobe = 1;
        if (cfg.nprobe > 64) die("nprobe must be <= 64");
        if (cfg.offsets[nl] != n) die("offsets[-1] != n");

        cfg.early_term = (int)arg_long(argc, argv, "--early-term", 0);
        if (cfg.early_term) {
            const char *rf = arg_val(argc, argv, "--radius", NULL);
            if (!rf) die("--early-term needs --radius");
            cfg.radius = read_f32(rf, (size_t)nl);
        }
        if (mode == MODE_IVFPQ) {
            const char *pcf = arg_val(argc, argv, "--pq-codes", NULL);
            const char *pbf = arg_val(argc, argv, "--pq-codebook", NULL);
            cfg.pq_m  = (int)arg_long(argc, argv, "--pq-m", 16);
            cfg.pq_ds = d / cfg.pq_m;
            cfg.pq_ksub = 256;
            if (!pcf || !pbf) die("ivfpq needs --pq-codes/--pq-codebook");
            if (cfg.pq_m < 1 || cfg.pq_m > 32 || d % cfg.pq_m) die("--pq-m must divide d and be <= 32");
            cfg.pq_codes = (const uint8_t *)read_blob(pcf, (size_t)n * cfg.pq_m);
            cfg.pq_cb    = read_f32(pbf, (size_t)cfg.pq_m * cfg.pq_ksub * cfg.pq_ds);
            cfg.pq_partial = (int)arg_long(argc, argv, "--pq-partial", 1);
            const char *p2f = arg_val(argc, argv, "--pq-s2", NULL);
            cfg.pq_s2 = p2f ? read_f32(p2f, (size_t)n) : NULL;
            cfg.rerank  = (int)arg_long(argc, argv, "--rerank", 64);
            if (cfg.rerank < k) die("--rerank must be >= k");
            if (cfg.rerank > KNN_MAXK) die("--rerank must be <= KNN_MAXK");
        }
        if (mode == MODE_IVF8) {
            const char *i8f = arg_val(argc, argv, "--list-i8", NULL);
            const char *s2f = arg_val(argc, argv, "--list-s2", NULL);
            const char *scf = arg_val(argc, argv, "--list-scale", NULL);
            if (!i8f || !s2f || !scf)
                die("ivf8 needs --list-i8/--list-s2/--list-scale");
            cfg.list_i8 = (const int8_t *)read_blob(i8f, (size_t)n * d);
            cfg.list_s2 = read_f32(s2f, (size_t)n);
            cfg.list_s  = read_f32(scf, (size_t)n);
            cfg.rerank  = (int)arg_long(argc, argv, "--rerank", 64);
            if (cfg.rerank < k) die("--rerank must be >= k");
            if (cfg.rerank > KNN_MAXK) die("--rerank must be <= KNN_MAXK");
        }
    }

    float   *od = (float *)xaligned((size_t)nq * k * sizeof(float));
    int32_t *oi = (int32_t *)xaligned((size_t)nq * k * sizeof(int32_t));

    knn_stats st;
    memset(&st, 0, sizeof(st));

    /* warm-up (page-in base, warm instruction cache) -- discarded */
    if (knn_search(&cfg, Q, nq, od, oi, &st, mode) != 0) die("search failed");
    double warmup_comps = (double)st.dist_comps;
    free(st.lat_ms);

    double *rep_total = (double *)malloc(sizeof(double) * (size_t)reps);
    double *rep_p50 = (double *)malloc(sizeof(double) * (size_t)reps);
    double *rep_p95 = (double *)malloc(sizeof(double) * (size_t)reps);
    double *rep_p99 = (double *)malloc(sizeof(double) * (size_t)reps);
    double *rep_qps = (double *)malloc(sizeof(double) * (size_t)reps);
    long long comps = 0, rows = 0, rr = 0, pruned = 0, pqcut = 0;
    double bytes = 0, sbytes = 0;
    int32_t first_id = nq > 0 ? oi[0] : -1;

    for (int r = 0; r < reps; r++) {
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        if (knn_search(&cfg, Q, nq, od, oi, &st, mode) != 0) die("search failed");
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double total = (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) / 1e6;
        double *L = (double *)malloc(sizeof(double) * (size_t)nq);
        memcpy(L, st.lat_ms, sizeof(double) * (size_t)nq);
        qsort(L, (size_t)nq, sizeof(double), cmp_d);
        rep_total[r] = total;
        rep_p50[r] = pct(L, nq, 0.50);
        rep_p95[r] = pct(L, nq, 0.95);
        rep_p99[r] = pct(L, nq, 0.99);
        rep_qps[r] = (double)nq / (total / 1e3);
        comps = st.dist_comps;
        rows = st.rows_stream;
        rr = st.rerank_rows;
        pruned = st.lists_pruned;
        pqcut = st.pq_pruned;
        bytes = st.scan_bytes;
        sbytes = st.stream_bytes;
        free(L);
        free(st.lat_ms);
    }

    double *tmp = (double *)malloc(sizeof(double) * (size_t)reps);
    memcpy(tmp, rep_total, sizeof(double) * (size_t)reps); qsort(tmp, (size_t)reps, sizeof(double), cmp_d);
    double total_med = tmp[reps / 2], total_min = tmp[0];
    memcpy(tmp, rep_p50, sizeof(double) * (size_t)reps); qsort(tmp, (size_t)reps, sizeof(double), cmp_d);
    double p50_med = tmp[reps / 2];
    memcpy(tmp, rep_p95, sizeof(double) * (size_t)reps); qsort(tmp, (size_t)reps, sizeof(double), cmp_d);
    double p95_med = tmp[reps / 2];
    memcpy(tmp, rep_p99, sizeof(double) * (size_t)reps); qsort(tmp, (size_t)reps, sizeof(double), cmp_d);
    double p99_med = tmp[reps / 2];
    memcpy(tmp, rep_qps, sizeof(double) * (size_t)reps); qsort(tmp, (size_t)reps, sizeof(double), cmp_d);
    double qps_med = tmp[reps / 2];
    free(tmp);

    /* optional: dump ids / dists of the last rep for correctness checking */
    {
        const char *di = arg_val(argc, argv, "--dump-ids", NULL);
        const char *dd = arg_val(argc, argv, "--dump-dist", NULL);
        if (di) {
            FILE *f = fopen(di, "wb");
            if (!f) die("cannot open --dump-ids output");
            fwrite(oi, sizeof(int32_t), (size_t)nq * k, f);
            fclose(f);
        }
        if (dd) {
            FILE *f = fopen(dd, "wb");
            if (!f) die("cannot open --dump-dist output");
            fwrite(od, sizeof(float), (size_t)nq * k, f);
            fclose(f);
        }
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);

    const char *out = arg_val(argc, argv, "--out", NULL);
    FILE *o = out ? fopen(out, "w") : stdout;
    if (!o) die("cannot open output");

    fprintf(o,
        "{\"mode\":\"%s\",\"backend\":\"%s\",\"threads\":%d,\"qb\":%d,\"nprobe\":%d,"
        "\"n\":%d,\"d\":%d,\"nq\":%d,\"k\":%d,\"reps\":%d,"
        "\"qps_median\":%.3f,\"total_ms_median\":%.3f,\"total_ms_min\":%.3f,"
        "\"p50_ms\":%.4f,\"p95_ms\":%.4f,\"p99_ms\":%.4f,"
        "\"dist_comps_per_query\":%.1f,\"dist_comps\":%lld,"
        "\"scan_mb_per_query\":%.3f,\"stream_mb_per_query\":%.3f,"
        "\"effective_bw_gbs\":%.2f,\"indirect\":%d,"
        "\"i8_backend\":\"%s\",\"rerank\":%d,\"early_term\":%d,"
        "\"rerank_per_query\":%.1f,\"lists_pruned_per_query\":%.2f,"
        "\"pq_pruned_per_query\":%.0f,\"pq_prune_pct\":%.2f,"
        "\"rows_stream_per_query\":%.0f,"
        "\"peak_rss_mb\":%.1f,\"first_id\":%d,"
        "\"total_ms_reps\":[",
        mode_s, knn_backend(), threads, (mode == MODE_SIMD_BATCH ? qb : 0), cfg.nprobe,
        n, d, nq, k, reps,
        qps_med, total_med, total_min, p50_med, p95_med, p99_med,
        (double)comps / nq, comps,
        bytes / nq / (1024.0 * 1024.0),
        sbytes / nq / (1024.0 * 1024.0),
        (sbytes / 1e9) / (total_med / 1e3),
        cfg.indirect,
        knn_i8_backend(), cfg.rerank, cfg.early_term,
        (double)rr / nq, (double)pruned / nq,
        (double)pqcut / nq, comps > 0 ? 100.0 * (double)pqcut / (double)comps : 0.0,
        (double)rows / nq,
        (double)ru.ru_maxrss / (1024.0 * 1024.0), first_id);
    for (int r = 0; r < reps; r++) fprintf(o, "%s%.3f", r ? "," : "", rep_total[r]);
    fprintf(o, "],\"p50_reps\":[");
    for (int r = 0; r < reps; r++) fprintf(o, "%s%.4f", r ? "," : "", rep_p50[r]);
    fprintf(o, "]}\n");
    if (out) fclose(o);
    (void)warmup_comps;
    return 0;
}

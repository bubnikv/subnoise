/* e04bench: DeepCW v2 narrow (e04) through its fused window kernel (dcwn, SDRIAK's C++), for the same cost unit as
 * dcwsbench: CPU time per second of audio on one channel. Input: the window tiles e04's stitcher (L/G/S 1/2/3 s)
 * makes of the pack's simulator streams (tiles.bin), run one after another as a skimmer runs a channel's windows.
 *
 *   e04bench e04.fused tiles.bin [--reps N] [--ref f | --write-ref f] [--isa generic|sse|avx2|neon] [--int8 1]
 *
 * --int8 1: the matrix layers in int8 (dcwn_set_int8; AVX-VNNI where the CPU has it, else portable C). Its parity
 * against a float reference is reported, not judged (int8 is a different rounding; its accuracy is measured on
 * clips, not here).
 *
 * Timing: thread CPU time (min and median of N), wall time; no hardware counters needed. Parity as dcwsbench:
 * log-probabilities within 0.02 and the top class differing in <= 0.1 % of frames. Built with a C++ compiler
 * together with the dcwn sources (run.sh).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif
void *dcwn_load(const char *path, int verify, const char *isa, char *err, int errlen);
unsigned dcwn_out_frames(unsigned T);
void dcwn_run(void *h, const float *tile, unsigned T, float *logp, const char *isa, float *key);
const char *dcwn_isa(void *h);
const char *dcwn_set_int8(void *h, int mode);
#ifdef __cplusplus
}
#endif

typedef struct { int n; float secs; int *T; float **x; } kbin;

static kbin read_kbin(const char *path) {
    kbin k = {0};
    FILE *f = fopen(path, "rb");
    char mg[4];
    if (!f || fread(mg, 1, 4, f) != 4 || memcmp(mg, "KBIN", 4) || fread(&k.n, 4, 1, f) != 1 ||
        fread(&k.secs, 4, 1, f) != 1) {
        fprintf(stderr, "bad %s\n", path);
        exit(1);
    }
    k.T = (int *)malloc(sizeof(int) * k.n);
    k.x = (float **)malloc(sizeof(float *) * k.n);
    for (int i = 0; i < k.n; i++) {
        if (fread(&k.T[i], 4, 1, f) != 1) exit(1);
        k.x[i] = (float *)malloc(sizeof(float) * 3 * (size_t)k.T[i]);
        if (fread(k.x[i], 4, 3 * (size_t)k.T[i], f) != 3 * (size_t)k.T[i]) exit(1);
    }
    fclose(f);
    return k;
}

static double ms(struct timespec a, struct timespec b) {
    return (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: e04bench e04.fused tiles.bin [--reps N] [--ref f | --write-ref f] [--isa I] [--int8 1]\n"); return 2; }
    const char *blob = argv[1], *data = argv[2], *ref = NULL, *wref = NULL, *isa = "";
    int reps = 5, int8 = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ref")) ref = argv[i + 1];
        else if (!strcmp(argv[i], "--write-ref")) wref = argv[i + 1];
        else if (!strcmp(argv[i], "--isa")) isa = argv[i + 1];
        else if (!strcmp(argv[i], "--int8")) int8 = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (reps < 1) return 2;
    kbin k = read_kbin(data);
    char err[512] = "";
    void *mod = dcwn_load(blob, 0, isa, err, sizeof err);
    if (!mod) { fprintf(stderr, "%s\n", err); return 1; }
    const char *q8 = int8 ? dcwn_set_int8(mod, 1) : "";
    size_t tot = 0;
    for (int i = 0; i < k.n; i++) tot += dcwn_out_frames((unsigned)k.T[i]);
    float *dump = (float *)calloc(tot * 43, sizeof(float));
    double *cpu = (double *)malloc(sizeof(double) * reps), wall_best = 1e300;
    for (int r = 0; r < reps; r++) {
        struct timespec t0, c0, t1, c1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
        size_t at = 0;
        for (int i = 0; i < k.n; i++) {
            dcwn_run(mod, k.x[i], (unsigned)k.T[i], dump + at * 42, isa, dump + tot * 42 + at);
            at += dcwn_out_frames((unsigned)k.T[i]);
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        cpu[r] = ms(c0, c1);
        if (ms(t0, t1) < wall_best) wall_best = ms(t0, t1);
    }
    double s = k.secs, first = cpu[0], last = cpu[reps - 1];
    qsort(cpu, reps, sizeof(double), cmpd);
    printf("isa %s%s%s | cpu_ms_per_chs min %.4f median %.4f | last/first %.2f | wall_ms_per_chs %.4f | channels_per_core %.0f"
           " | %.1f min audio, %d tiles, reps %d\n", dcwn_isa(mod), *q8 ? " int8 " : "", q8, cpu[0] / s, cpu[reps / 2] / s, last / first,
           wall_best / s, s * 1e3 / cpu[0], s / 60, k.n, reps);
    if (wref) {
        FILE *f = fopen(wref, "wb");
        if (!f || fwrite(dump, sizeof(float), tot * 43, f) != tot * 43) { fprintf(stderr, "cannot write %s\n", wref); return 1; }
        fclose(f);
    }
    if (ref) {
        float *rv = (float *)malloc(sizeof(float) * tot * 43);
        FILE *f = fopen(ref, "rb");
        if (!f || fread(rv, sizeof(float), tot * 43, f) != tot * 43) { fprintf(stderr, "cannot read %s\n", ref); return 1; }
        fclose(f);
        double dmax = 0;
        size_t flip = 0;
        for (size_t t = 0; t < tot; t++) {
            const float *a = dump + t * 42, *b = rv + t * 42;
            int ia = 0, ib = 0;
            for (int c = 0; c < 42; c++) {
                double x = a[c] < -30 ? -30 : a[c], y = b[c] < -30 ? -30 : b[c], d = x > y ? x - y : y - x;
                if (!(d <= dmax)) dmax = d;
                if (a[c] > a[ia]) ia = c;
                if (b[c] > b[ib]) ib = c;
            }
            flip += ia != ib;
        }
        double fl = 100.0 * flip / tot;
        if (*q8) {
            printf("int8 vs the float reference: max |diff| %.2e, top class differs in %.3f %% of %zu frames (reported)\n",
                   dmax, fl, tot);
            return 0;
        }
        printf("parity: max |diff| %.2e, top class differs in %.3f %% of %zu frames: %s\n", dmax, fl, tot,
               dmax <= 0.02 && fl <= 0.1 ? "PASS" : "FAIL");
        if (!(dmax <= 0.02 && fl <= 0.1)) return 3;
    }
    return 0;
}

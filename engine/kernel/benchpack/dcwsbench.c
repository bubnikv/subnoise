/* dcwsbench: the streaming kernel's speed and parity on any target (x86, AArch64, AArch32; Linux, Android/Termux,
 * Raspberry Pi OS). One translation unit with the kernel (no dlopen), plain C99 + POSIX clocks; hardware counters
 * only where the OS allows them (Android and Raspberry Pi OS often do not: then n/a).
 *
 *   dcwsbench <blob.dcws> <mags.bin> [--nch C] [--block B] [--reps N] [--ref ref.bin] [--write-ref ref.bin]
 *
 * Every stream of mags.bin (3-bin magnitudes, the kernel's input) goes through dcws_push_multi in groups of C
 * channels, B input frames per push, then dcws_flush_multi, N times. Per second of audio ("channel-second") it
 * reports thread CPU time (minimum and median over the repetitions, and the last against the first: a rise means
 * thermal throttling), wall time, and cycles / instructions when perf counters are available. --ref compares the
 * outputs with a reference run (log-probabilities clamped at -30, key logits): max |difference| and the share of
 * frames whose most likely class differs; PASS within 0.02 and 0.1 %.
 */
#define _GNU_SOURCE
#ifdef DCWS_EXTERN      /* linked against the x86 / AArch64 dispatcher and its variants instead (the runtime ISA choice) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct dcws_model dcws_model;
typedef struct dcws_chan dcws_chan;
dcws_model *dcws_load(const char *path);
long dcws_state_bytes(const dcws_model *m);
dcws_chan *dcws_open(const dcws_model *m, int mag_input);
void dcws_close(dcws_chan *c);
long dcws_push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp, float **key,
                     const long *max_out, long *n_out);
long dcws_flush_multi(dcws_chan **ch, int n, float **logp, float **key, const long *max_out, long *n_out);
int dcws_set_int8(dcws_model *m, int on);
int dcws_int8_fast(void);
int dcws_set_attn8(dcws_model *m, int on);
const char *dcws_isa(void);
#else
#include "dcws.c"
#endif

#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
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
    k.T = malloc(sizeof(int) * k.n);
    k.x = malloc(sizeof(float *) * k.n);
    for (int i = 0; i < k.n; i++) {
        if (fread(&k.T[i], 4, 1, f) != 1) exit(1);
        k.x[i] = malloc(sizeof(float) * 3 * (size_t)k.T[i]);
        if (fread(k.x[i], 4, 3 * (size_t)k.T[i], f) != 3 * (size_t)k.T[i]) exit(1);
    }
    fclose(f);
    return k;
}

static int perf_open(int config) {
#if defined(__linux__) && defined(SYS_perf_event_open)
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.size = sizeof a;
    a.type = PERF_TYPE_HARDWARE;
    a.config = (unsigned long long)config;
    a.disabled = 1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
#else
    (void)config;
    return -1;
#endif
}

static void perf_ctl(int fd, int on) {
#if defined(__linux__)
    if (fd < 0) return;
    if (on) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
    else ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
#else
    (void)fd; (void)on;
#endif
}

static double perf_read(int fd) {
    uint64_t v = 0;
    if (fd < 0 || read(fd, &v, 8) != 8) return -1;
    return (double)v;
}

static double ms(struct timespec a, struct timespec b) {
    return (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: dcwsbench blob.dcws mags.bin [--nch C] [--block B] [--reps N] "
                                    "[--ref f] [--write-ref f] [--int8 1] [--attn8 1]\n"); return 2; }
    const char *blob = argv[1], *data = argv[2], *ref = NULL, *wref = NULL;
    int reps = 5, nch = 1, block = 32, int8 = 0, attn8 = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--nch")) nch = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--block")) block = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ref")) ref = argv[i + 1];
        else if (!strcmp(argv[i], "--write-ref")) wref = argv[i + 1];
        else if (!strcmp(argv[i], "--int8")) int8 = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--attn8")) attn8 = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (reps < 1 || nch < 1 || block < 1) return 2;
    kbin k = read_kbin(data);
    dcws_model *mod = dcws_load(blob);
    if (!mod) { fprintf(stderr, "cannot load %s\n", blob); return 1; }
    if (int8 && dcws_set_int8(mod, 1)) { fprintf(stderr, "dcws_set_int8 failed\n"); return 1; }
    if (attn8 && dcws_set_attn8(mod, 1)) { fprintf(stderr, "dcws_set_attn8 failed\n"); return 1; }
#ifdef DCWS_EXTERN
    printf("isa %s | ", dcws_isa());
#endif
    if (int8) printf("int8 matrix layers (%s) | ", dcws_int8_fast() ? "fast" : "portable C");
    if (attn8) printf("int8 attention | ");
    size_t tot = 0, *base = malloc(sizeof(size_t) * k.n);
    for (int i = 0; i < k.n; i++) { base[i] = tot; tot += (size_t)(k.T[i] - 1) / 2 + 1; }
    float *dump = calloc(tot * 43, sizeof(float));
    dcws_chan **ch = malloc(sizeof(void *) * nch);
    const float **in = malloc(sizeof(float *) * nch);
    float **lp = malloc(sizeof(float *) * nch), **ky = malloc(sizeof(float *) * nch);
    long *fr = malloc(sizeof(long) * nch), *mx = malloc(sizeof(long) * nch), *no = malloc(sizeof(long) * nch),
         *got = malloc(sizeof(long) * nch);
    double *cpu = malloc(sizeof(double) * reps), wall_best = 1e300, cyc_best = -1, ins_best = -1;
    int fc = perf_open(PERF_COUNT_HW_CPU_CYCLES), fi = perf_open(PERF_COUNT_HW_INSTRUCTIONS);
    for (int r = 0; r < reps; r++) {
        struct timespec t0, c0, t1, c1;
        perf_ctl(fc, 1); perf_ctl(fi, 1);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
        for (int g = 0; g < k.n; g += nch) {
            int n = k.n - g < nch ? k.n - g : nch, Tm = 0;
            for (int c = 0; c < n; c++) {
                ch[c] = dcws_open(mod, 1);
                if (!ch[c]) { fprintf(stderr, "out of memory\n"); return 1; }
                got[c] = 0;
                if (k.T[g + c] > Tm) Tm = k.T[g + c];
            }
            for (int a = 0; a < Tm; a += block) {
                for (int c = 0; c < n; c++) {
                    int T = k.T[g + c];
                    fr[c] = a >= T ? 0 : (T - a < block ? T - a : block);
                    in[c] = k.x[g + c] + 3 * (size_t)(a < T ? a : 0);
                    size_t to = (size_t)(T - 1) / 2 + 1;
                    lp[c] = dump + (base[g + c] + got[c]) * 42;
                    ky[c] = dump + tot * 42 + base[g + c] + got[c];
                    mx[c] = (long)to - got[c];
                }
                if (dcws_push_multi(ch, n, in, fr, lp, ky, mx, no) < 0) { fprintf(stderr, "push failed\n"); return 1; }
                for (int c = 0; c < n; c++) got[c] += no[c];
            }
            for (int c = 0; c < n; c++) {
                size_t to = (size_t)(k.T[g + c] - 1) / 2 + 1;
                lp[c] = dump + (base[g + c] + got[c]) * 42;
                ky[c] = dump + tot * 42 + base[g + c] + got[c];
                mx[c] = (long)to - got[c];
            }
            if (dcws_flush_multi(ch, n, lp, ky, mx, no) < 0) { fprintf(stderr, "flush failed\n"); return 1; }
            for (int c = 0; c < n; c++) dcws_close(ch[c]);
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        perf_ctl(fc, 0); perf_ctl(fi, 0);
        cpu[r] = ms(c0, c1);
        if (ms(t0, t1) < wall_best) wall_best = ms(t0, t1);
        double cy = perf_read(fc), in_ = perf_read(fi);
        if (cy > 0 && (cyc_best < 0 || cy < cyc_best)) { cyc_best = cy; ins_best = in_; }
    }
    double s = k.secs, first = cpu[0], last = cpu[reps - 1];
    qsort(cpu, reps, sizeof(double), cmpd);
    printf("cpu_ms_per_chs min %.4f median %.4f | last/first %.2f | wall_ms_per_chs %.4f | channels_per_core %.0f",
           cpu[0] / s, cpu[reps / 2] / s, last / first, wall_best / s, s * 1e3 / cpu[0]);
    if (cyc_best > 0) printf(" | Mcycles_per_chs %.3f Minstr_per_chs %.3f", cyc_best / s / 1e6, ins_best / s / 1e6);
    else printf(" | counters n/a");
    printf(" | state %.2f MB/channel | %.1f min audio, %d streams, nch %d, block %d, reps %d\n",
           dcws_state_bytes(mod) / 1048576.0, s / 60, k.n, nch, block, reps);
    if (wref) {
        FILE *f = fopen(wref, "wb");
        if (!f || fwrite(dump, sizeof(float), tot * 43, f) != tot * 43) { fprintf(stderr, "cannot write %s\n", wref); return 1; }
        fclose(f);
    }
    if (ref) {
        float *rv = malloc(sizeof(float) * tot * 43);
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
                if (!(d <= dmax)) dmax = d;          /* NaN propagates */
                if (a[c] > a[ia]) ia = c;
                if (b[c] > b[ib]) ib = c;
            }
            flip += ia != ib;
            double d = dump[tot * 42 + t] - rv[tot * 42 + t];
            d = d < 0 ? -d : d;
            if (!(d <= dmax)) dmax = d;
        }
        double fl = 100.0 * flip / tot;
        printf("parity: max |diff| %.2e, top class differs in %.3f %% of %zu frames: %s\n", dmax, fl, tot,
               dmax <= 0.02 && fl <= 0.1 ? "PASS" : "FAIL");
        if (!(dmax <= 0.02 && fl <= 0.1)) return 3;
    }
    return 0;
}

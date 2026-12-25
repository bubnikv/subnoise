/* kbench: the C kernels on real-air inputs (scripts/kernel_bench_data.py), timed by user-space cycles.
 *
 *   kbench e04    <libdcwn.so> <blob.fused> <tiles.bin> [--reps N] [--out f]
 *   kbench stream <libdcws.so> <blob.dcws>  <mags.bin>  [--reps N] [--out f] [--nch C] [--block B]
 *
 * e04: every recorded stitcher tile through dcwn_run, one after another (as a skimmer runs a channel's windows).
 * stream: the magnitude streams through dcws_push_multi in groups of C channels, B input frames per push, then
 * dcws_flush_multi. Reported per second of audio ("channel-second"): user cycles (perf_event_open: robust to time
 * slicing on a loaded machine), instructions, thread CPU time; the minimum over N repetitions. --out writes the
 * outputs (log-probs, then key) of the last repetition for parity checks.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef struct { int n; float secs; int *T; float **x; } kbin;

static kbin read_kbin(const char *path) {
    kbin k = {0};
    FILE *f = fopen(path, "rb");
    char mg[4];
    if (!f || fread(mg, 1, 4, f) != 4 || memcmp(mg, "KBIN", 4) || fread(&k.n, 4, 1, f) != 1 || fread(&k.secs, 4, 1, f) != 1) {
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

static int perf_open(uint64_t config) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.size = sizeof a;
    a.type = PERF_TYPE_HARDWARE;
    a.config = config;
    a.disabled = 1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
}

typedef struct { int fc, fi; struct timespec t0, c0; } meter;
typedef struct { double cycles, instr, cpu_ms, wall_ms; } reading;

static void m_start(meter *m) {
    ioctl(m->fc, PERF_EVENT_IOC_RESET, 0);
    ioctl(m->fi, PERF_EVENT_IOC_RESET, 0);
    clock_gettime(CLOCK_MONOTONIC, &m->t0);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &m->c0);
    ioctl(m->fc, PERF_EVENT_IOC_ENABLE, 0);
    ioctl(m->fi, PERF_EVENT_IOC_ENABLE, 0);
}

static reading m_stop(meter *m) {
    ioctl(m->fc, PERF_EVENT_IOC_DISABLE, 0);
    ioctl(m->fi, PERF_EVENT_IOC_DISABLE, 0);
    struct timespec t1, c1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
    uint64_t c = 0, i = 0;
    if (read(m->fc, &c, 8) != 8) c = 0;
    if (read(m->fi, &i, 8) != 8) i = 0;
    reading r = {(double)c, (double)i, (c1.tv_sec - m->c0.tv_sec) * 1e3 + (c1.tv_nsec - m->c0.tv_nsec) / 1e6,
                 (t1.tv_sec - m->t0.tv_sec) * 1e3 + (t1.tv_nsec - m->t0.tv_nsec) / 1e6};
    return r;
}

static void *sym(void *h, const char *n) {
    void *p = dlsym(h, n);
    if (!p) { fprintf(stderr, "no %s\n", n); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: see the header\n"); return 2; }
    const char *mode = argv[1], *libp = argv[2], *blob = argv[3], *data = argv[4], *out = NULL;
    int reps = 5, nch = 1, block = 32;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--nch")) nch = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--block")) block = atoi(argv[i + 1]);
    }
    kbin k = read_kbin(data);
    void *h = dlopen(libp, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    meter m = {perf_open(PERF_COUNT_HW_CPU_CYCLES), perf_open(PERF_COUNT_HW_INSTRUCTIONS)};
    if (m.fc < 0 || m.fi < 0) { fprintf(stderr, "perf_event_open failed\n"); return 1; }
    reading best = {1e300, 1e300, 1e300, 1e300};
    float *dump = NULL;
    size_t dump_n = 0;
    if (!strcmp(mode, "e04")) {
        void *(*load)(const char *, int, const char *, char *, int) = sym(h, "dcwn_load");
        unsigned (*outf)(unsigned) = sym(h, "dcwn_out_frames");
        void (*run)(void *, const float *, unsigned, float *, const char *, float *) = sym(h, "dcwn_run");
        char err[512] = "";
        void *mod = load(blob, 0, "", err, sizeof err);
        if (!mod) { fprintf(stderr, "%s\n", err); return 1; }
        size_t tot = 0;
        for (int i = 0; i < k.n; i++) tot += outf(k.T[i]);
        dump = malloc(sizeof(float) * tot * 43);
        dump_n = tot * 43;
        for (int r = 0; r < reps; r++) {
            size_t at = 0;
            m_start(&m);
            for (int i = 0; i < k.n; i++) {
                unsigned to = outf(k.T[i]);
                run(mod, k.x[i], (unsigned)k.T[i], dump + at * 42, "", dump + tot * 42 + at);
                at += to;
            }
            reading x = m_stop(&m);
            if (x.cycles < best.cycles) best = x;
        }
    } else if (!strcmp(mode, "stream")) {
        void *(*load)(const char *) = sym(h, "dcws_load");
        void *(*open)(void *, int) = sym(h, "dcws_open");
        void (*close_)(void *) = sym(h, "dcws_close");
        long (*push)(void **, int, const float *const *, const long *, float **, float **, const long *, long *) =
            sym(h, "dcws_push_multi");
        long (*flush)(void **, int, float **, float **, const long *, long *) = sym(h, "dcws_flush_multi");
        void *mod = load(blob);
        if (!mod) { fprintf(stderr, "cannot load %s\n", blob); return 1; }
        size_t tot = 0, *base = malloc(sizeof(size_t) * k.n);
        for (int i = 0; i < k.n; i++) { base[i] = tot; tot += (size_t)(k.T[i] - 1) / 2 + 1; }
        dump = calloc(tot * 43, sizeof(float));
        dump_n = tot * 43;
        void **ch = malloc(sizeof(void *) * nch);
        const float **in = malloc(sizeof(float *) * nch);
        float **lp = malloc(sizeof(float *) * nch), **ky = malloc(sizeof(float *) * nch);
        long *fr = malloc(sizeof(long) * nch), *mx = malloc(sizeof(long) * nch), *no = malloc(sizeof(long) * nch),
             *got = malloc(sizeof(long) * nch);
        for (int r = 0; r < reps; r++) {
            m_start(&m);
            for (int g = 0; g < k.n; g += nch) {
                int n = k.n - g < nch ? k.n - g : nch, Tm = 0;
                for (int c = 0; c < n; c++) {
                    ch[c] = open(mod, 1);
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
                    push(ch, n, in, fr, lp, ky, mx, no);
                    for (int c = 0; c < n; c++) got[c] += no[c];
                }
                for (int c = 0; c < n; c++) {
                    size_t to = (size_t)(k.T[g + c] - 1) / 2 + 1;
                    lp[c] = dump + (base[g + c] + got[c]) * 42;
                    ky[c] = dump + tot * 42 + base[g + c] + got[c];
                    mx[c] = (long)to - got[c];
                }
                flush(ch, n, lp, ky, mx, no);
                for (int c = 0; c < n; c++) close_(ch[c]);
            }
            reading x = m_stop(&m);
            if (x.cycles < best.cycles) best = x;
        }
    } else {
        fprintf(stderr, "mode e04 | stream\n");
        return 2;
    }
    double s = k.secs;
    printf("%s %s: %.3f Mcycles/ch-s, %.3f Minstr/ch-s (IPC %.2f), cpu %.3f ms/ch-s, wall %.3f ms/ch-s "
           "(%.1f min audio, best of %d)\n", mode, libp, best.cycles / s / 1e6, best.instr / s / 1e6,
           best.instr / best.cycles, best.cpu_ms / s, best.wall_ms / s, s / 60, reps);
    if (out) {
        FILE *f = fopen(out, "wb");
        fwrite(dump, sizeof(float), dump_n, f);
        fclose(f);
    }
    return 0;
}

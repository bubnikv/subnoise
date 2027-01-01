/* SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE) */
/* x86 runtime dispatch for the streaming kernel: one library for every x86-64 PC. dcws.c is compiled four times
 * into the same library: AVX2+FMA with AVX-VNNI (fast int8, dcws_set_int8: Intel 12th gen, Zen 5 and later), AVX2+FMA
 * with AVX-512 VNNI + VL at 256 bits (fast int8 on Cascade / Ice / Tiger / Rocket Lake, Zen 4), AVX2+FMA
 * (x86-64-v3, Haswell 2013 and later) and the x86-64 baseline (SSE2),
 * each with its public functions renamed (dcws_rename.h); the public dcws_* functions here forward to the variant
 * the CPU supports, chosen once at load. DCWS_ISA=sse / avx2 / vnni / vnni512 in the environment forces that variant
 * when the CPU has it (tests).
 * Results: AVX2 as libdcws.so built for x86-64-v3; SSE within float rounding of it (tests/test_kernel_stream.py).
 *
 *   cc -O3 -march=x86-64-v3 -ffast-math -fPIC -DDCWS_VARIANT=dcws_avx2_ -include dcws_rename.h -c dcws.c -o a.o
 *   cc -O3 -ffast-math -fPIC -DDCWS_VARIANT=dcws_sse_ -include dcws_rename.h -c dcws.c -o s.o
 *   cc -O2 -fPIC -shared -o libdcws.so dcws_dispatch.c a.o s.o -lm         (engine/kernel/stream/build.sh)
 *
 * AArch64: two variants, ARMv8.2 dotprod (sdot: fast int8; Cortex-A55 / A75 / A76 and later, Pi 5, most phones since
 * ~2018) and plain ARMv8 NEON (Cortex-A53 / A72 / A73: Pi 3 / 4, older phones), chosen by getauxval(AT_HWCAP)
 * HWCAP_ASIMDDP; DCWS_ISA=neon forces the plain one. A third, ARMv8.6 i8mm (smmla: Cortex-A510 / A710 / X2 and
 * later), is preferred where AT_HWCAP2 has HWCAP2_I8MM; DCWS_ISA=dot forces the dotprod one.
 */
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

typedef struct dcws_model dcws_model;
typedef struct dcws_chan dcws_chan;
#define DCWS_API __attribute__((visibility("default")))

#define DCWS_DECL(P)                                                                                                \
    void P##release_workspace(void);                                                                                \
    void P##free(dcws_model *m);                                                                                    \
    dcws_model *P##load(const char *path);                                                                          \
    void P##info(const dcws_model *m, int *out);                                                                    \
    long P##state_bytes(const dcws_model *m);                                                                       \
    dcws_chan *P##open(const dcws_model *m, int mag_input);                                                         \
    void P##close(dcws_chan *c);                                                                                    \
    long P##out_capacity(const dcws_chan *c, long frames);                                                          \
    long P##flush_capacity(const dcws_chan *c);                                                                     \
    long P##push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,            \
                       float **key, const long *max_out, long *n_out);                                              \
    long P##flush_multi(dcws_chan **ch, int n, float **logp, float **key, const long *max_out, long *n_out);        \
    long P##push_multi_aux(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,        \
                           float **key, float **aux, const long *max_out, long *n_out);                            \
    long P##flush_multi_aux(dcws_chan **ch, int n, float **logp, float **key, float **aux, const long *max_out,     \
                            long *n_out);                                                                           \
    long P##push(dcws_chan *c, const float *in, long frames, float *logp, float *key, long max_out);                \
    long P##flush(dcws_chan *c, float *logp, float *key, long max_out);                                            \
    int P##set_int8(dcws_model *m, int on);                                                                         \
    int P##int8_fast(void);                                                                                        \
    int P##set_attn8(dcws_model *m, int on);
#if defined(__aarch64__)
DCWS_DECL(dcws_mm_)
DCWS_DECL(dcws_dot_)
DCWS_DECL(dcws_neon_)
#else
DCWS_DECL(dcws_vnni_)
DCWS_DECL(dcws_vnni512_)
DCWS_DECL(dcws_avx2_)
DCWS_DECL(dcws_sse_)
#endif

typedef struct {
    const char *name;
    void (*release_workspace)(void);
    void (*free_)(dcws_model *);
    dcws_model *(*load)(const char *);
    void (*info)(const dcws_model *, int *);
    long (*state_bytes)(const dcws_model *);
    dcws_chan *(*open)(const dcws_model *, int);
    void (*close)(dcws_chan *);
    long (*out_capacity)(const dcws_chan *, long);
    long (*flush_capacity)(const dcws_chan *);
    long (*push_multi)(dcws_chan **, int, const float *const *, const long *, float **, float **, const long *, long *);
    long (*flush_multi)(dcws_chan **, int, float **, float **, const long *, long *);
    long (*push_multi_aux)(dcws_chan **, int, const float *const *, const long *, float **, float **, float **,
                           const long *, long *);
    long (*flush_multi_aux)(dcws_chan **, int, float **, float **, float **, const long *, long *);
    long (*push)(dcws_chan *, const float *, long, float *, float *, long);
    long (*flush)(dcws_chan *, float *, float *, long);
    int (*set_int8)(dcws_model *, int);
    int (*int8_fast)(void);
    int (*set_attn8)(dcws_model *, int);
} dcws_vt;

#define DCWS_VT(P, N) {N, P##release_workspace, P##free, P##load, P##info, P##state_bytes, P##open, P##close,     \
                       P##out_capacity, P##flush_capacity, P##push_multi, P##flush_multi, P##push_multi_aux,         \
                       P##flush_multi_aux, P##push, P##flush, P##set_int8, P##int8_fast, P##set_attn8}
#if defined(__aarch64__)
static const dcws_vt VT_MM = DCWS_VT(dcws_mm_, "neon+dotprod+i8mm");
static const dcws_vt VT_DOT = DCWS_VT(dcws_dot_, "neon+dotprod");
static const dcws_vt VT_NEON = DCWS_VT(dcws_neon_, "neon");
static const dcws_vt *vt = &VT_NEON;

__attribute__((constructor)) static void dcws_pick(void) {
    const char *f = getenv("DCWS_ISA");
    const int dot = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    const int mm = dot && (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
    if (f && !strcmp(f, "neon")) vt = &VT_NEON;
    else if (f && !strcmp(f, "dot") && dot) vt = &VT_DOT;
    else if (mm) vt = &VT_MM;
    else if (dot) vt = &VT_DOT;
}
#else
static const dcws_vt VT_VNNI = DCWS_VT(dcws_vnni_, "avx2+vnni");
static const dcws_vt VT_VNNI512 = DCWS_VT(dcws_vnni512_, "avx2+avx512vnni");
static const dcws_vt VT_AVX2 = DCWS_VT(dcws_avx2_, "avx2");
static const dcws_vt VT_SSE = DCWS_VT(dcws_sse_, "sse");
static const dcws_vt *vt = &VT_SSE;

__attribute__((constructor)) static void dcws_pick(void) {
    const char *f = getenv("DCWS_ISA");
    __builtin_cpu_init();
    const int avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const int vnni = avx2 && __builtin_cpu_supports("avxvnni");
    /* libgcc sets the AVX-512 features only when the OS saves the AVX-512 state (XCR0) */
    const int vnni512 = avx2 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl");
    if (f && !strcmp(f, "sse")) vt = &VT_SSE;
    else if (f && !strcmp(f, "avx2") && avx2) vt = &VT_AVX2;
    else if (f && !strcmp(f, "vnni512") && vnni512) vt = &VT_VNNI512;
    else if (vnni) vt = &VT_VNNI;
    else if (vnni512) vt = &VT_VNNI512;
    else if (avx2) vt = &VT_AVX2;
}
#endif

DCWS_API const char *dcws_isa(void) { return vt->name; }
DCWS_API void dcws_release_workspace(void) { vt->release_workspace(); }
DCWS_API void dcws_free(dcws_model *m) { vt->free_(m); }
DCWS_API dcws_model *dcws_load(const char *path) { return vt->load(path); }
DCWS_API void dcws_info(const dcws_model *m, int *out) { vt->info(m, out); }
DCWS_API long dcws_state_bytes(const dcws_model *m) { return vt->state_bytes(m); }
DCWS_API dcws_chan *dcws_open(const dcws_model *m, int mag_input) { return vt->open(m, mag_input); }
DCWS_API void dcws_close(dcws_chan *c) { vt->close(c); }
DCWS_API long dcws_out_capacity(const dcws_chan *c, long frames) { return vt->out_capacity(c, frames); }
DCWS_API long dcws_flush_capacity(const dcws_chan *c) { return vt->flush_capacity(c); }
DCWS_API long dcws_push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                              float **key, const long *max_out, long *n_out) {
    return vt->push_multi(ch, n, in, frames, logp, key, max_out, n_out);
}
DCWS_API long dcws_flush_multi(dcws_chan **ch, int n, float **logp, float **key, const long *max_out, long *n_out) {
    return vt->flush_multi(ch, n, logp, key, max_out, n_out);
}
DCWS_API long dcws_push_multi_aux(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                                  float **key, float **aux, const long *max_out, long *n_out) {
    return vt->push_multi_aux(ch, n, in, frames, logp, key, aux, max_out, n_out);
}
DCWS_API long dcws_flush_multi_aux(dcws_chan **ch, int n, float **logp, float **key, float **aux, const long *max_out,
                                   long *n_out) {
    return vt->flush_multi_aux(ch, n, logp, key, aux, max_out, n_out);
}
DCWS_API long dcws_push(dcws_chan *c, const float *in, long frames, float *logp, float *key, long max_out) {
    return vt->push(c, in, frames, logp, key, max_out);
}
DCWS_API long dcws_flush(dcws_chan *c, float *logp, float *key, long max_out) {
    return vt->flush(c, logp, key, max_out);
}
DCWS_API int dcws_set_int8(dcws_model *m, int on) { return vt->set_int8(m, on); }
DCWS_API int dcws_int8_fast(void) { return vt->int8_fast(); }
DCWS_API int dcws_set_attn8(dcws_model *m, int on) { return vt->set_attn8(m, on); }

/*
 * deepcw_narrow_kernel_vnni.cpp — deepcw_narrow_kernel.inc's int8 encoder (encode_q8_vnni) on AVX2 + FMA +
 * AVX-VNNI (vpdpbusd, VEX: Intel 12th gen and later, Zen 5). Built with -mavx2 -mfma -mavxvnni; elsewhere a stub.
 * deepcw_narrow_fused.cpp calls it only when the CPU has AVX2, FMA and AVX-VNNI. Its own unit: the float encoders
 * must not pick up VNNI code on CPUs without it. (AVX-512 VNNI's EVEX form, _mm256_dpbusd_epi32 or a 512-bit
 * core, is the same operation: not built here.)
 *
 * Part of SDRIAK. GPL-3.0-or-later.
 */
#include "deepcw_narrow_kernel.h"

#if defined(__AVX2__) && defined(__FMA__) && defined(__AVXVNNI__)

#include <immintrin.h>

#include "deepcw_narrow_v8_avx2.inc"

#define DCWN_Q8_VNNI 1
#define DCWN_ENCODE_Q8 encode_q8_vnni
#include "deepcw_narrow_kernel.inc"

bool dcwn::vnni_compiled() { return true; }

#else

void dcwn::encode_q8_vnni(const Net &, const NetQ8 &, const float *, const float *, unsigned, float *, float *) {}
bool dcwn::vnni_compiled() { return false; }

#endif

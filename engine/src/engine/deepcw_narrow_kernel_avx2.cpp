/*
 * deepcw_narrow_kernel_avx2.cpp — deepcw_narrow_kernel.inc on AVX2 + FMA.
 * Built with -mavx2 -mfma (/arch:AVX2) on x86; elsewhere it compiles to a
 * stub. deepcw_narrow_fused.cpp calls it only when the CPU has both.
 *
 * vrcp: rcpps and one Newton step. vexp: Cephes expf (S. L. Moshier), the range reduction by ln 2 in two
 * parts and its degree-5 polynomial, the power of two added into the
 * exponent; about 1 ulp.
 *
 * Part of SDRIAK. GPL-3.0-or-later.
 */
#include "deepcw_narrow_kernel.h"

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))

#include <immintrin.h>

#include "deepcw_narrow_v8_avx2.inc"

#define DCWN_ENCODE encode_avx2
#define DCWN_MATMUL matmul_avx2
#include "deepcw_narrow_kernel.inc"

bool dcwn::avx2_compiled() { return true; }

#else

void dcwn::encode_avx2(const Net &, const float *, const float *, unsigned, float *, float *) {}
void dcwn::matmul_avx2(const float *, unsigned, unsigned, const float *, unsigned, const float *, float *) {}
bool dcwn::avx2_compiled() { return false; }

#endif

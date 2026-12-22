// fft.h — FFTW (single precision) for many threads: plans are made once per size under a mutex and
// executed with the new-array interface on fftwf_malloc'ed buffers, which is thread-safe.
// Part of subnoise.
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include <fftw3.h>

namespace csim {

using cf = std::complex<float>;

// A buffer FFTW accepts for any plan (its alignment).
template <typename T>
class FftwBuf {
public:
    explicit FftwBuf(size_t n = 0) { resize(n); }
    ~FftwBuf() { if (m_p) fftwf_free(m_p); }
    FftwBuf(const FftwBuf &) = delete;
    FftwBuf &operator=(const FftwBuf &) = delete;
    void resize(size_t n) {
        if (n <= m_n) return;
        if (m_p) fftwf_free(m_p);
        m_p = static_cast<T *>(fftwf_malloc(sizeof(T) * n));
        m_n = n;
    }
    T *data() { return m_p; }
    T &operator[](size_t i) { return m_p[i]; }
    size_t capacity() const { return m_n; }

private:
    T *m_p = nullptr;
    size_t m_n = 0;
};

// In-place complex FFT of n points; forward (sign -1) or backward (+1, unnormalised).
void fft_c2c(cf *data, size_t n, bool forward);
// Real -> n/2+1 complex, and back (unnormalised). in and out must be distinct FFTW buffers.
void fft_r2c(float *in, cf *out, size_t n);
void fft_c2r(cf *in, float *out, size_t n);

inline size_t next_pow2(size_t n) {
    size_t m = 1;
    while (m < n) m <<= 1;
    return m;
}

} // namespace csim

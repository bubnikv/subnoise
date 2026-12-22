// fft.cpp — see fft.h. Part of subnoise.
#include "fft.h"

#include <map>
#include <mutex>
#include <tuple>

namespace csim {
namespace {

std::mutex g_plan_mutex;

enum Kind { kC2CF, kC2CB, kR2C, kC2R };

fftwf_plan plan_for(Kind kind, size_t n) {
    static std::map<std::pair<int, size_t>, fftwf_plan> plans;
    const std::lock_guard<std::mutex> lock(g_plan_mutex);
    auto key = std::make_pair(static_cast<int>(kind), n);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;
    // plan on scratch buffers of the same alignment the callers use (fftwf_malloc)
    FftwBuf<cf> a(n + 1), b(n + 1);
    FftwBuf<float> r(2 * n + 2);
    const int ni = static_cast<int>(n);
    fftwf_plan p = nullptr;
    auto *fa = reinterpret_cast<fftwf_complex *>(a.data());
    auto *fb = reinterpret_cast<fftwf_complex *>(b.data());
    switch (kind) {
    case kC2CF: p = fftwf_plan_dft_1d(ni, fa, fa, FFTW_FORWARD, FFTW_ESTIMATE); break;
    case kC2CB: p = fftwf_plan_dft_1d(ni, fa, fa, FFTW_BACKWARD, FFTW_ESTIMATE); break;
    case kR2C: p = fftwf_plan_dft_r2c_1d(ni, r.data(), fb, FFTW_ESTIMATE); break;
    case kC2R: p = fftwf_plan_dft_c2r_1d(ni, fb, r.data(), FFTW_ESTIMATE); break;
    }
    plans.emplace(key, p);
    return p;
}

} // namespace

void fft_c2c(cf *data, size_t n, bool forward) {
    auto *d = reinterpret_cast<fftwf_complex *>(data);
    fftwf_execute_dft(plan_for(forward ? kC2CF : kC2CB, n), d, d);
}

void fft_r2c(float *in, cf *out, size_t n) {
    fftwf_execute_dft_r2c(plan_for(kR2C, n), in, reinterpret_cast<fftwf_complex *>(out));
}

void fft_c2r(cf *in, float *out, size_t n) {
    // c2r destroys its input, as FFTW documents: callers pass a scratch spectrum
    fftwf_execute_dft_c2r(plan_for(kC2R, n), reinterpret_cast<fftwf_complex *>(in), out);
}

} // namespace csim

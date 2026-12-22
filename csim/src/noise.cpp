// noise.cpp — see noise.h. Part of subnoise.
#include "noise.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "fft.h"

namespace csim {
namespace {

double pareto(Rng &rng, double a) { return std::pow(1.0 - rng.uniform(), -1.0 / a) - 1.0; }   // numpy's Lomax
double rayleigh(Rng &rng, double scale) { return scale * std::sqrt(-2.0 * std::log(1.0 - rng.uniform())); }

int64_t poisson(Rng &rng, double lam) {
    if (lam > 30) return std::max<int64_t>(0, std::llround(rng.normal(lam, std::sqrt(lam))));
    const double L = std::exp(-lam);
    int64_t k = 0;
    double p = 1.0;
    while (true) {
        p *= rng.uniform();
        if (p <= L) return k;
        k++;
    }
}

double snr_amp(double snr500_db, double fs) { return std::sqrt(2.0 * std::pow(10.0, snr500_db / 10) * (2.0 / fs) * 500.0); }

} // namespace

void qrn_crashes(Audio &out, double fs, Rng &rng, double rate_hz, double level_db, double correlation) {
    const size_t n = out[0].size();
    const int64_t n_crash = poisson(rng, rate_hz * static_cast<double>(n) / fs);
    std::vector<float> burst;
    for (int64_t c = 0; c < n_crash; c++) {
        const size_t start = static_cast<size_t>(rng.integers(static_cast<int64_t>(n)));
        const size_t dur = static_cast<size_t>(fs * std::exp(rng.uniform(std::log(0.003), std::log(0.4))));
        const double amp = std::pow(10.0, level_db / 20) * (pareto(rng, 2.5) + 0.3);
        burst.assign(dur, 0.0f);
        // a cluster of sub-strokes, each a decaying noise burst
        for (int64_t k = 0, ns = 1 + rng.integers(7); k < ns; k++) {
            const size_t s = static_cast<size_t>(rng.integers(static_cast<int64_t>(std::max<size_t>(dur, 1))));
            const double tau = rng.uniform(0.0005, 0.02), g = pareto(rng, 2.0) + 0.2;
            for (size_t i = s; i < dur; i++)
                burst[i] += static_cast<float>(rng.normal() * std::exp(-static_cast<double>(i - s) / fs / tau) * g);
        }
        const size_t end = std::min(n, start + dur);
        for (auto &ch : out) {
            const float g = static_cast<float>(amp * (correlation + (1 - correlation) * rayleigh(rng, 0.8)));
            for (size_t i = start; i < end; i++) ch[i] += g * burst[i - start];
        }
    }
}

void crackle(Audio &out, Rng &rng, double prob, double level_db) {
    const float lvl = static_cast<float>(std::pow(10.0, level_db / 20));
    for (auto &ch : out)
        for (float &v : ch)
            if (rng.uniform() < prob) v += lvl * static_cast<float>(rng.normal());
}

void powerline_noise(Audio &out, double fs, Rng &rng, double line_hz, double level_db) {
    static const float pulse[5] = {1.0f, -0.7f, 0.4f, -0.2f, 0.1f};
    const size_t n = out[0].size();
    const double period = fs / (2 * line_hz);
    for (auto &ch : out) {
        const double lvl = std::pow(10.0, (level_db + rng.normal(0, 6)) / 20);   // local: differs per antenna
        const double phase = rng.uniform(0, period);
        const double fm = rng.uniform(0.05, 1), pm = rng.uniform(0, 6.3);
        const int64_t count = static_cast<int64_t>(static_cast<double>(n) / period) + 1;
        for (int64_t j = 0; j < count; j++) {
            const double kk = static_cast<double>(j) * period + phase + rng.normal(0, 0.02 * period);
            if (kk < 0 || kk >= static_cast<double>(n) - 8) continue;
            const size_t k = static_cast<size_t>(kk);
            const double mod = 1 + 0.5 * std::sin(2 * M_PI * fm * static_cast<double>(k) / fs + pm);
            for (int i = 0; i < 5; i++) ch[k + i] += static_cast<float>(lvl * pulse[i] * mod * rng.normal());
        }
    }
}

std::vector<float> carrier(size_t n, double fs, double freq_hz, Rng &rng) {   // tone().real: a birdie, a tuner
    const double drift = rng.normal(0, 3), pn_hz = rng.uniform(0, 2);
    const double pn_sd = pn_hz / std::sqrt(fs), t_last = std::max(static_cast<double>(n - 1) / fs, 1e-9);
    double ph = rng.uniform(0, 2 * M_PI), pn = 0.0;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / fs;
        double f = freq_hz + drift * (t / t_last - 0.5);
        if (pn_hz > 0) {
            pn += rng.normal() * pn_sd;
            f += pn;
        }
        ph += 2 * M_PI * f / fs;
        x[i] = static_cast<float>(std::cos(ph));
    }
    return x;
}

std::vector<float> ssb_splatter(size_t n, double fs, Rng &rng, double center_hz, double bw_hz) {
    const size_t m = next_pow2(n), nf = m / 2 + 1;
    thread_local FftwBuf<cf> spec;
    thread_local FftwBuf<float> r;
    spec.resize(nf);
    r.resize(m);
    // voice-like spectrum: a Gaussian around the centre, falling above 800 Hz
    for (size_t i = 0; i < nf; i++) {
        const double f = static_cast<double>(i) * fs / m;
        const double shape = std::exp(-0.5 * std::pow((f - center_hz) / (bw_hz / 3), 2)) / std::sqrt(1 + std::pow(f / 800, 2));
        spec[i] = cf(static_cast<float>(rng.normal() * shape / m), static_cast<float>(rng.normal() * shape / m));
    }
    fft_c2r(spec.data(), r.data(), m);
    std::vector<float> x(r.data(), r.data() + n);
    // syllabic envelope: |white noise * Hann(fs / 4)| (by FFT), with pauses in 0.3 s blocks
    const size_t L = static_cast<size_t>(fs / 4);
    const size_t mc = next_pow2(n + L);
    thread_local FftwBuf<float> a, h;
    thread_local FftwBuf<cf> A, H;
    a.resize(mc), h.resize(mc), A.resize(mc / 2 + 1), H.resize(mc / 2 + 1);
    std::fill(a.data(), a.data() + mc, 0.0f);
    std::fill(h.data(), h.data() + mc, 0.0f);
    for (size_t i = 0; i < n; i++) a[i] = static_cast<float>(rng.normal());
    for (size_t i = 0; i < L; i++) h[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * M_PI * i / (L - 1)));
    fft_r2c(a.data(), A.data(), mc);
    fft_r2c(h.data(), H.data(), mc);
    for (size_t i = 0; i < mc / 2 + 1; i++) A[i] *= H[i] / static_cast<float>(mc);
    fft_c2r(A.data(), a.data(), mc);
    const size_t off = (L - 1) / 2, blk = static_cast<size_t>(fs * 0.3);
    std::vector<uint8_t> talk(n / blk + 1);
    for (auto &t : talk) t = rng.uniform() > 0.3;
    double s2 = 0, s = 0;
    for (size_t i = 0; i < n; i++) {
        x[i] *= std::fabs(a[i + off]) * (talk[i / blk] ? 1.0f : 0.0f);
        s += x[i];
        s2 += static_cast<double>(x[i]) * x[i];
    }
    const double mean = s / n, sd = std::sqrt(std::max(s2 / n - mean * mean, 0.0));
    for (float &v : x) v = static_cast<float>(v / (sd + 1e-9));
    return x;
}

std::vector<float> fsk(size_t n, double fs, Rng &rng, double center_hz, double shift_hz, double baud, int tones) {
    const size_t sym_len = std::max<size_t>(static_cast<size_t>(fs / baud), 1);
    std::vector<float> x(n);
    double ph = 0.0;
    int64_t sym = 0;
    for (size_t i = 0; i < n; i++) {
        if (i % sym_len == 0) sym = rng.integers(tones);
        ph += 2 * M_PI * (center_hz + (static_cast<double>(sym) - (tones - 1) / 2.0) * shift_hz) / fs;
        x[i] = static_cast<float>(std::cos(ph));
    }
    if (rng.uniform() < 0.5) {   // a transmission that starts or stops inside the window
        const size_t a = static_cast<size_t>(rng.integers(static_cast<int64_t>(n)));
        if (rng.uniform() < 0.5) std::fill(x.begin(), x.begin() + static_cast<long>(a), 0.0f);
    }
    return x;
}

void radar_pulses(Audio &out, double fs, Rng &rng, double level_db) {   // OTH radar "woodpecker"
    const size_t n = out[0].size();
    const double prf = rng.uniform(10, 50);
    const size_t period = static_cast<size_t>(fs / prf);
    const size_t width = std::max<size_t>(static_cast<size_t>(fs * rng.uniform(0.001, 0.005)), 1);
    const double lvl = std::pow(10.0, level_db / 20);
    std::vector<float> burst(width);
    for (size_t s = static_cast<size_t>(rng.integers(static_cast<int64_t>(period))); s + width < n; s += period) {
        for (auto &b : burst) b = static_cast<float>(rng.normal() * lvl);
        for (auto &ch : out) {
            const float g = static_cast<float>(rng.uniform(0.5, 1.0));
            for (size_t i = 0; i < width; i++) ch[s + i] += burst[i] * g;
        }
    }
}

void add_noise(Audio &out, double fs, const Noise &nc, Rng &rng) {
    const size_t n = out[0].size();
    if (nc.qrn_rate_hz > 0) qrn_crashes(out, fs, rng, nc.qrn_rate_hz, nc.qrn_level_db);
    if (nc.crackle_prob > 0) crackle(out, rng, nc.crackle_prob, nc.crackle_level_db);
    if (!std::isnan(nc.powerline_db)) powerline_noise(out, fs, rng, nc.line_hz, nc.powerline_db);
    for (const auto &[f, lvl] : nc.carriers) {
        const std::vector<float> x = carrier(n, fs, f, rng);
        for (auto &ch : out) {
            const float g = static_cast<float>(snr_amp(lvl, fs) * rng.uniform(0.3, 1.0));
            for (size_t i = 0; i < n; i++) ch[i] += g * x[i];
        }
    }
    for (const auto &[fc, lvl] : nc.ssb) {
        const std::vector<float> x = ssb_splatter(n, fs, rng, fc);
        const double g0 = std::pow(10.0, lvl / 20) * std::sqrt(500.0 * 2 / fs);
        for (auto &ch : out) {
            const float g = static_cast<float>(g0 * rng.uniform(0.3, 1.0));
            for (size_t i = 0; i < n; i++) ch[i] += g * x[i];
        }
    }
    for (const Fsk &k : nc.fsk) {
        const std::vector<float> x = k.ft8 ? fsk(n, fs, rng, k.center_hz, 6.25, 6.25, 8) : fsk(n, fs, rng, k.center_hz, 170.0, 45.45, 2);
        for (auto &ch : out) {
            const float g = static_cast<float>(snr_amp(k.level_db, fs) * rng.uniform(0.3, 1.0));
            for (size_t i = 0; i < n; i++) ch[i] += g * x[i];
        }
    }
    if (!std::isnan(nc.radar_db)) radar_pulses(out, fs, rng, nc.radar_db);
}

} // namespace csim

// stream.cpp — see stream.h. Part of subnoise.
#include "stream.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace csim {

// multi-resolution features (FeatureCfg::short_win), out of line (sim.cpp's rendering keeps its code generation)
__attribute__((noinline)) void features_multires(const float *audio, size_t n, const FeatureCfg &f, float *out) {
    if (f.norm != 1 || f.repr != 0) throw std::invalid_argument("short_win needs the running norm and magnitudes");
    const int N = f.fft_length, pad = N / 2, nb = f.bin_hi - f.bin_lo, wl = f.short_win;
    if (wl <= 0 || wl > N) throw std::invalid_argument("short_win must be in (0, fft_length]");
    const int frames = num_frames(n, f), off = (N - wl) / 2;
    const size_t cnt = static_cast<size_t>(frames) * nb;
    std::vector<float> mag(cnt), smag(cnt), tmp(2 * cnt);
    magnitudes(audio, n, f, mag.data());
    normalize_running(mag.data(), frames, nb, f, out);                  // [L, gain]
    std::vector<float> wre(static_cast<size_t>(wl) * nb), wim(static_cast<size_t>(wl) * nb);
    for (int b = 0; b < nb; b++)
        for (int i = 0; i < wl; i++) {
            const double w = 0.5 - 0.5 * std::cos(2 * M_PI * i / wl);          // np.hanning(wl + 1)[:-1]
            const double ang = -2 * M_PI * static_cast<double>(i + off) * (f.bin_lo + b) / N;
            wre[static_cast<size_t>(b) * wl + i] = static_cast<float>(w * std::cos(ang));
            wim[static_cast<size_t>(b) * wl + i] = static_cast<float>(w * std::sin(ang));
        }
    const int64_t L = static_cast<int64_t>(n);
    std::vector<float> frame(wl);
    for (int t = 0; t < frames; t++) {
        const int64_t s0 = static_cast<int64_t>(t) * f.hop_length - pad + off;
        for (int i = 0; i < wl; i++) {                                    // reflect padding (np.pad "reflect")
            int64_t j = s0 + i;
            if (j < 0) j = -j;
            if (j >= L) j = 2 * (L - 1) - j;
            frame[i] = audio[j];
        }
        for (int b = 0; b < nb; b++) {
            const float *cr = wre.data() + static_cast<size_t>(b) * wl, *ci = wim.data() + static_cast<size_t>(b) * wl;
            float re = 0, im = 0;
            for (int i = 0; i < wl; i++) {
                re += frame[i] * cr[i];
                im += frame[i] * ci[i];
            }
            smag[static_cast<size_t>(t) * nb + b] = std::sqrt(re * re + im * im);
        }
    }
    normalize_running(smag.data(), frames, nb, f, tmp.data());
    std::copy(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(cnt), out + 2 * cnt);   // L_short
}

int char_class(char c) {
    static const char *kChars = ",./0123456789?ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
    for (int i = 0; kChars[i]; i++)
        if (kChars[i] == c) return i;
    return -1;
}

namespace {

uint64_t mix(uint64_t a, uint64_t b) {   // splitmix64 of a combined key: independent per-scene seeds
    uint64_t z = a * 0x9E3779B97F4A7C15ull + b + 0x632BE59BD9B4E019ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

} // namespace

BatchStream::BatchStream(const SamplerCfg &cfg, uint64_t seed, int batch, int threads, int depth, double difficulty)
    : m_cfg(cfg), m_seed(seed), m_batch(batch), m_depth(std::max(depth, 1)), m_difficulty(difficulty) {
    for (int i = 0; i < std::max(threads, 1); i++) m_threads.emplace_back([this] { worker(); });
}

BatchStream::~BatchStream() {
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_space_cv.notify_all();
    m_ready_cv.notify_all();
    for (auto &t : m_threads) t.join();
}

Batch BatchStream::render_batch(uint64_t index, double difficulty) const {
    Batch b;
    b.batch = m_batch;
    FeatureCfg f;
    f.norm = m_cfg.feat_norm;
    f.repr = m_cfg.feat_repr;
    f.short_win = m_cfg.feat_short;
    b.n_ant = m_cfg.n_ant * f.channels();       // input channels
    for (int i = 0; i < m_batch; i++) {
        const uint64_t scene = index * static_cast<uint64_t>(m_batch) + static_cast<uint64_t>(i);
        Rng rng(mix(m_seed, scene));
        Scene sc = random_scene(rng, difficulty, m_cfg);
        if (m_cfg.p_bed > 0 && m_cfg.beds && m_cfg.bed_len > 0) {
            Rng br(mix(m_seed ^ 0x5EEDBED5EEDBED5Eull, scene));
            if (br.uniform() < m_cfg.p_bed) {
                const int64_t nb = static_cast<int64_t>(m_cfg.beds->size() / m_cfg.bed_len);
                for (int a = 0; a < sc.n_ant; a++)
                    sc.bed.push_back(m_cfg.beds->data() + static_cast<size_t>(br.integers(nb)) * m_cfg.bed_len);
            }
        }
        Rendered r = render_scene(sc, mix(m_seed ^ 0xA5A5A5A5A5A5A5A5ull, scene), f, false);
        if (i == 0) {
            b.frames = r.frames;
            b.bins = r.bins;
            b.out_frames = r.out_frames;
            b.feats.reserve(static_cast<size_t>(m_batch) * r.feats.size());
        }
        b.key.insert(b.key.end(), r.key.begin(), r.key.end());
        b.snr_inst.insert(b.snr_inst.end(), r.snr.begin(), r.snr.end());
        b.trunc_s.insert(b.trunc_s.end(), r.trunc_s.begin(), r.trunc_s.end());
        b.trunc_e.insert(b.trunc_e.end(), r.trunc_e.begin(), r.trunc_e.end());
        b.joined.insert(b.joined.end(), r.joined.begin(), r.joined.end());
        b.feats.insert(b.feats.end(), r.feats.begin(), r.feats.end());
        int64_t len = 0;
        for (char c : r.label) {
            if (const char *pl = prosign_letters(c)) {     // a prosign symbol: its letters (sim.h)
                for (; *pl; pl++) {
                    b.targets.push_back(char_class(*pl));
                    len++;
                }
                continue;
            }
            const int k = char_class(c);
            if (k >= 0) {
                b.targets.push_back(k);
                len++;
            }
        }
        b.lengths.push_back(len);
        b.snr.push_back(sc.has_target ? static_cast<float>(sc.target.snr_db) : std::nanf(""));
    }
    return b;
}

void BatchStream::worker() {
    while (true) {
        uint64_t index;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_space_cv.wait(lock, [&] { return m_stop || m_next_claim < m_next_out + static_cast<uint64_t>(m_depth); });
            if (m_stop) return;
            index = m_next_claim++;
        }
        const double d = m_cfg.curriculum_steps > 0
            ? std::min(1.0, 0.2 + 0.8 * static_cast<double>(index) / m_cfg.curriculum_steps) : m_difficulty.load();
        Batch b = render_batch(index, d);
        {
            const std::lock_guard<std::mutex> lock(m_mutex);
            m_ready.emplace(index, std::move(b));
        }
        m_ready_cv.notify_all();
    }
}

Batch BatchStream::next() {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_ready_cv.wait(lock, [&] { return m_stop || m_ready.count(m_next_out) > 0; });
    auto it = m_ready.find(m_next_out);
    Batch b = std::move(it->second);
    m_ready.erase(it);
    m_next_out++;
    lock.unlock();
    m_space_cv.notify_all();
    return b;
}

} // namespace csim

// sim.cpp — see sim.h. Part of subnoise.
#include "sim.h"

#include "fastmath.h"

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <numeric>
#include <sstream>

namespace csim {

// ============================================================================ keying

const char *morse_code(char c) {
    switch (c) {
    case 'A': return ".-";    case 'B': return "-...";  case 'C': return "-.-.";  case 'D': return "-..";
    case 'E': return ".";     case 'F': return "..-.";  case 'G': return "--.";   case 'H': return "....";
    case 'I': return "..";    case 'J': return ".---";  case 'K': return "-.-";   case 'L': return ".-..";
    case 'M': return "--";    case 'N': return "-.";    case 'O': return "---";   case 'P': return ".--.";
    case 'Q': return "--.-";  case 'R': return ".-.";   case 'S': return "...";   case 'T': return "-";
    case 'U': return "..-";   case 'V': return "...-";  case 'W': return ".--";   case 'X': return "-..-";
    case 'Y': return "-.--";  case 'Z': return "--..";  case '0': return "-----"; case '1': return ".----";
    case '2': return "..---"; case '3': return "...--"; case '4': return "....-"; case '5': return ".....";
    case '6': return "-...."; case '7': return "--..."; case '8': return "---.."; case '9': return "----.";
    case ',': return "--..--"; case '.': return ".-.-.-"; case '/': return "-..-."; case '?': return "..--..";
    // prosigns, one symbol each (sent run together; the label writes their letters, prosign_letters)
    case '+': return ".-.-.";   case '=': return "-...-";   case '*': return "...-.-";  case '(': return "-.--.";
    case '&': return ".-...";   case '#': return "-...-.-"; case '!': return "...-.";   case '%': return "........";
    default: return nullptr;
    }
}

const char *prosign_letters(char c) {
    switch (c) {
    case '+': return "AR"; case '=': return "BT"; case '*': return "SK"; case '(': return "KN";
    case '&': return "AS"; case '#': return "BK"; case '!': return "SN"; case '%': return "HH";
    default: return nullptr;
    }
}

namespace {

std::vector<std::string> split_words(const std::string &text) {     // str.split()
    std::vector<std::string> w;
    std::istringstream is(text);
    for (std::string t; is >> t;) w.push_back(t);
    return w;
}

std::string join_words(const std::vector<std::string> &w, size_t from = 0) {
    std::string s;
    for (size_t i = from; i < w.size(); i++) {
        if (i > from) s += ' ';
        s += w[i];
    }
    return s;
}

struct Interval { bool mark; double dur; int ci; };

// _intervals(): (mark, duration s, index of the character in text or -1)
std::vector<Interval> intervals(const std::string &text, const Style &s, Rng &rng) {
    const double dit = s.dit_s();
    double fw_char = 0.0, fw_word = 0.0;
    if (s.farnsworth_wpm > 0 && s.farnsworth_wpm < s.wpm) {
        const double c = s.wpm, sp = s.farnsworth_wpm;
        const double ta = (60.0 * c - 37.2 * sp) / (sp * c);
        fw_char = 3.0 * ta / 19.0 / dit;
        fw_word = 7.0 * ta / 19.0 / dit;
    }
    size_t n_el = 1;
    for (char ch : text) {
        const char *code = morse_code(ch);
        n_el += (code ? std::char_traits<char>::length(code) : 0) + 1;
    }
    // slow random walk of the speed
    std::vector<double> speed(n_el);
    double acc = 0.0;
    const double norm = std::sqrt(static_cast<double>(std::max<size_t>(n_el, 1)));
    for (size_t i = 0; i < n_el; i++) {
        acc += rng.normal();
        speed[i] = std::exp(s.speed_drift * (acc / norm) * 2.0);
    }
    auto sp = [&](size_t k) { return speed[std::min(k, n_el - 1)]; };
    const double imb = s.on_off_imbalance * dit;
    auto jit = [&](bool manual) {
        if (!manual || s.jitter <= 0) return 1.0;
        return std::clamp(std::exp(rng.normal() * s.jitter), 0.35, 2.5);
    };
    const bool auto_dit = s.keyer == kPaddle || s.keyer == kBug;
    const bool auto_dah = s.keyer == kPaddle;
    std::vector<Interval> out;
    size_t k = 0;
    // words as text.split(" "): positions index into text
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t end = text.find(' ', pos);
        if (end == std::string::npos) end = text.size();
        // Farnsworth per whole word (never switched inside a word); a draw only for a partial share
        const bool fw = fw_char > 0 && (s.farnsworth_word_prob >= 1.0 ||
                                        (s.farnsworth_word_prob > 0 && rng.uniform() < s.farnsworth_word_prob));
        for (size_t ci = pos; ci < end; ci++) {
            const char *code = morse_code(text[ci]);
            if (!code) continue;
            const size_t len = std::char_traits<char>::length(code);
            for (size_t ei = 0; ei < len; ei++) {
                const double d = dit * sp(k);
                k++;
                if (code[ei] == '.')
                    out.push_back({true, d * s.dit_ratio * jit(!auto_dit) + imb, static_cast<int>(ci)});
                else
                    out.push_back({true, d * (s.weight + (s.dit_ratio - 1.0)) * jit(!auto_dah) + imb, static_cast<int>(ci)});
                if (ei + 1 < len) {
                    const double gap = d * (s.element_gap - (s.dit_ratio - 1.0) * 0.5);
                    out.push_back({false, std::max(gap * jit(!auto_dit) - imb, 0.25 * d), -1});
                }
            }
            if (ci + 1 < end) {
                const double g = fw ? fw_char : s.char_gap;
                out.push_back({false, std::max(dit * sp(k) * g * jit(true) - imb, 0.5 * dit), -1});
            }
        }
        if (end < text.size()) {
            const double g = fw ? fw_word : s.word_gap;
            double gap = std::max(dit * sp(k) * g * jit(true) - imb, 1.5 * dit);
            if (s.pause_prob > 0 && rng.uniform() < s.pause_prob)
                gap += std::exp(rng.uniform(std::log(s.pause_min_s), std::log(s.pause_max_s)));
            out.push_back({false, gap, -1});
        }
        pos = end + 1;
    }
    return out;
}

// ramp_kernel()
std::vector<float> ramp_kernel(double rise_s, int fs, int kind) {
    const int n = std::max(static_cast<int>(std::lround(rise_s * fs)), 1);
    if (n <= 1 || kind == kHard) return {1.0f};
    std::vector<double> k(n);
    if (kind == kBlackmanHarris) {
        for (int i = 0; i < n; i++) {
            const double x = static_cast<double>(i) / n;
            k[i] = 0.35875 - 0.48829 * std::cos(2 * M_PI * x) + 0.14128 * std::cos(4 * M_PI * x) -
                   0.01168 * std::cos(6 * M_PI * x);
        }
    } else {   // np.hanning(n + 2)[1:-1]
        for (int i = 0; i < n; i++) k[i] = 0.5 - 0.5 * std::cos(2 * M_PI * (i + 1) / (n + 1));
    }
    const double sum = std::accumulate(k.begin(), k.end(), 0.0);
    std::vector<float> o(n);
    for (int i = 0; i < n; i++) o[i] = static_cast<float>(k[i] / sum);
    return o;
}

} // namespace

double estimate_duration(const std::string &text, const Style &s) {
    double units = 0.0;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t end = text.find(' ', pos);
        if (end == std::string::npos) end = text.size();
        for (size_t i = pos; i < end; i++) {
            const char *code = morse_code(text[i]);
            const size_t len = code ? std::char_traits<char>::length(code) : 0;
            for (size_t e = 0; e < len; e++) units += code[e] == '-' ? s.weight : 1.0;
            units += s.element_gap * static_cast<double>(len > 0 ? len - 1 : 0) + s.char_gap;
        }
        units += s.word_gap - s.char_gap;
        pos = end + 1;
    }
    const double eff = s.farnsworth_wpm > 0 ? s.farnsworth_wpm : s.wpm;
    double t = units * s.dit_s() * std::pow(s.wpm / eff, 0.7);
    if (s.pause_prob > 0) {   // the expected pause time over the word gaps
        const double gaps = static_cast<double>(std::count(text.begin(), text.end(), ' '));
        t += gaps * s.pause_prob * s.mean_pause_s();
    }
    return t;
}

std::string fit_text(const std::string &text, const Style &s, double max_s, Rng *rng, int min_words) {
    std::vector<std::string> words = split_words(text);
    size_t from = 0;
    if (rng && words.size() > 3 && rng->uniform() < 0.5)
        from = static_cast<size_t>(rng->integers(static_cast<int64_t>(words.size() / 2)));
    words.erase(words.begin(), words.begin() + static_cast<long>(from));
    while (static_cast<int>(words.size()) > min_words && estimate_duration(join_words(words), s) > max_s)
        words.pop_back();
    std::string out = join_words(words);
    while (out.size() > 1 && estimate_duration(out, s) > max_s) {
        out.pop_back();
        while (!out.empty() && out.back() == ' ') out.pop_back();
    }
    return out;
}

Keying key_text(const std::string &text, const Style &s, int fs, Rng &rng, double lead_s, double total_s) {
    const std::vector<Interval> ivs = intervals(text, s, rng);
    struct B { bool mark; int64_t a, b; int ci; };
    std::vector<B> bounds;
    int64_t t = std::lround(lead_s * fs);
    for (const auto &iv : ivs) {
        const int64_t n = std::max<int64_t>(std::lround(iv.dur * fs), 1);
        bounds.push_back({iv.mark, t, t + n, iv.ci});
        t += n;
    }
    const int64_t n_total = total_s > 0 ? std::lround(total_s * fs) : t + static_cast<int64_t>(0.3 * fs);
    Keying k;
    k.gate.assign(static_cast<size_t>(n_total), 0);
    std::vector<int64_t> first(text.size(), -1), last_end(text.size(), -1);
    for (const auto &b : bounds) {
        if (b.a >= n_total) break;
        if (!b.mark) continue;
        std::fill(k.gate.begin() + b.a, k.gate.begin() + std::min(b.b, n_total), 1);
        if (first[b.ci] < 0) first[b.ci] = b.a;
        last_end[b.ci] = b.b;
    }
    for (size_t ci = 0; ci < text.size(); ci++)
        if (first[ci] >= 0) k.spans.push_back({text[ci], first[ci], last_end[ci]});
    // np.convolve(gate, kernel, mode="same"), clipped to 0..1
    const std::vector<float> ker = ramp_kernel(s.rise_ms * 1e-3, fs, s.ramp);
    const int64_t L = static_cast<int64_t>(ker.size()), off = (L - 1) / 2;
    k.envelope.assign(static_cast<size_t>(n_total), 0.0f);
    if (L == 1) {
        for (int64_t i = 0; i < n_total; i++) k.envelope[i] = k.gate[i];
    } else {
        // only where the kernel spans an edge does the convolution differ from the gate: a window of
        // all key-down sums the whole (normalised) kernel, one of all key-up nothing
        std::vector<int32_t> ones(static_cast<size_t>(n_total) + 1, 0);
        for (int64_t i = 0; i < n_total; i++) ones[i + 1] = ones[i] + k.gate[i];
        double ksum = 0.0;
        for (float v : ker) ksum += v;
        for (int64_t i = 0; i < n_total; i++) {
            const int64_t m = i + off;
            const int64_t a = std::max<int64_t>(m - L + 1, 0), b = std::min<int64_t>(m + 1, n_total);
            const int32_t cnt = b > a ? ones[b] - ones[a] : 0;
            if (cnt == 0) continue;                                    // envelope already 0
            if (cnt == L) {
                k.envelope[i] = static_cast<float>(std::min(ksum, 1.0));
                continue;
            }
            double acc = 0.0;
            for (int64_t j = 0; j < L; j++) {
                const int64_t g = m - j;
                if (g >= 0 && g < n_total && k.gate[g]) acc += ker[j];
            }
            k.envelope[i] = static_cast<float>(std::clamp(acc, 0.0, 1.0));
        }
    }
    k.keydown_age.resize(static_cast<size_t>(n_total));
    int64_t last = -1000000000;
    for (int64_t i = 0; i < n_total; i++) {
        if (k.gate[i] && (i == 0 || !k.gate[i - 1])) last = i;
        k.keydown_age[i] = static_cast<float>(static_cast<double>(i - last) / fs);
    }
    return k;
}

// ============================================================================ channel

namespace {

// The process at its low rate fs_low (unit power, scaled), n_low samples covering n samples at fs.
std::vector<cf> doppler_low(size_t n, double fs, double spread_hz, Rng &rng, double &fs_low_out) {
    const double sigma = std::max(spread_hz, 1e-3) / 2.0;
    const double fs_low = std::min(fs, std::max(20.0, 16.0 * sigma));
    fs_low_out = fs_low;
    const size_t n_low = static_cast<size_t>(std::ceil(static_cast<double>(n) * fs_low / fs)) + 4;
    size_t m = next_pow2(std::max<size_t>(n_low + static_cast<size_t>(4 * fs_low / sigma), 64));
    m = std::min<size_t>(m, size_t(1) << 20);
    thread_local FftwBuf<cf> buf;
    buf.resize(m);
    cf *w = buf.data();
    for (size_t i = 0; i < m; i++) w[i] = cf(static_cast<float>(rng.normal()), static_cast<float>(rng.normal()));
    fft_c2c(w, m, true);
    double h2 = 0.0;
    for (size_t i = 0; i < m; i++) {
        const double f = (i < (m + 1) / 2 ? static_cast<double>(i) : static_cast<double>(i) - m) * fs_low / m;
        const double h = std::exp(-0.25 * (f / sigma) * (f / sigma));
        h2 += h * h;
        w[i] *= static_cast<float>(h);
    }
    fft_c2c(w, m, false);
    // ifft's 1/m, then the analytic normalisation E|z|^2 = 1
    const float scale = static_cast<float>(1.0 / m / std::sqrt(2.0 * h2 / m));
    std::vector<cf> low(n_low);
    for (size_t i = 0; i < n_low; i++) low[i] = w[i] * scale;
    return low;
}

// Linear interpolation of a low-rate series (rate fs_low) to n samples at fs: np.interp's grid.
template <typename T>
std::vector<T> interp_up(const std::vector<T> &low, size_t n, double fs, double fs_low) {
    std::vector<T> out(n);
    if (fs_low == fs) {
        std::copy(low.begin(), low.begin() + static_cast<long>(n), out.begin());
        return out;
    }
    const size_t n_low = low.size();
    const double r = fs_low / fs;
    for (size_t i = 0; i < n; i++) {
        const double x = static_cast<double>(i) * r;
        size_t j = static_cast<size_t>(x);
        if (j >= n_low - 1) j = n_low - 2;
        const float f = static_cast<float>(x - j);
        out[i] = low[j] * (1.0f - f) + low[j + 1] * f;
    }
    return out;
}

} // namespace

std::vector<cf> gaussian_doppler_process(size_t n, double fs, double spread_hz, Rng &rng) {
    double fs_low;
    const std::vector<cf> low = doppler_low(n, fs, spread_hz, rng, fs_low);
    return interp_up(low, n, fs, fs_low);
}

namespace {

// Slow log-normal QSB: the gain 10^(depth z / 20) computed at the process's low rate (>= 20 Hz for
// periods of 0.5 s and more) and interpolated, so pow runs ~160x less often than per sample.
std::vector<float> slow_lognormal(size_t n, double fs, double depth_db, double period_s, Rng &rng) {
    if (depth_db <= 0) return std::vector<float>(n, 1.0f);
    double fs_low;
    const std::vector<cf> z = doppler_low(n, fs, 1.0 / std::max(period_s, 0.5), rng, fs_low);
    std::vector<float> g(z.size());
    for (size_t i = 0; i < z.size(); i++)
        g[i] = static_cast<float>(std::pow(10.0, depth_db * (z[i].real() * std::sqrt(2.0)) / 20.0));
    return interp_up(g, n, fs, fs_low);
}

std::vector<cf> delayed(const std::vector<cf> &x, double d) {
    if (d <= 0) return x;
    const size_t n = x.size(), i = static_cast<size_t>(std::floor(d));
    const float frac = static_cast<float>(d - i);
    std::vector<cf> y(n, cf(0, 0));
    for (size_t k = i; k < n; k++) {
        cf v = x[k - i] * (1.0f - frac);
        if (frac > 0 && k >= i + 1) v += x[k - i - 1] * frac;
        y[k] = v;
    }
    return y;
}

} // namespace

std::vector<std::vector<cf>> apply_channel(const std::vector<cf> &x, double fs, const Channel &ch, int n_ant, Rng &rng,
                                           std::vector<float> *gain_pow) {
    const size_t n = x.size();
    std::vector<std::vector<cf>> out(static_cast<size_t>(n_ant), std::vector<cf>(n, cf(0, 0)));
    // the complex gain per antenna, only when asked for
    std::vector<std::vector<cf>> g(gain_pow ? static_cast<size_t>(n_ant) : 0, std::vector<cf>(gain_pow ? n : 0, cf(0, 0)));
    if (ch.paths.empty()) {
        for (int a = 0; a < n_ant; a++) {
            const cf g0 = std::polar(1.0f, static_cast<float>(rng.uniform(0, 2 * M_PI)));
            for (size_t i = 0; i < n; i++) out[a][i] = g0 * x[i];
            if (gain_pow) std::fill(g[a].begin(), g[a].end(), g0);
        }
    } else {
        std::vector<double> p_lin;
        for (const auto &p : ch.paths) p_lin.push_back(std::pow(10.0, p.gain_db / 10));
        const double tot = std::accumulate(p_lin.begin(), p_lin.end(), 0.0);
        const double rho = std::clamp(ch.antenna_correlation, 0.0, 1.0);
        for (size_t pi = 0; pi < ch.paths.size(); pi++) {
            const Path &p = ch.paths[pi];
            const float amp = static_cast<float>(std::sqrt(p_lin[pi] / tot));
            std::vector<cf> xd = delayed(x, p.delay_ms * 1e-3 * fs);
            const std::vector<cf> common = gaussian_doppler_process(n, fs, p.doppler_spread_hz, rng);
            std::vector<cf> rot;
            if (p.doppler_shift_hz != 0.0) {
                rot.resize(n);
                std::vector<float> ph(n), re(n), im(n);
                for (size_t i = 0; i < n; i++)
                    ph[i] = static_cast<float>(wrap_pi(2 * M_PI * p.doppler_shift_hz * static_cast<double>(i) / fs));
                polar_array(ph.data(), nullptr, re.data(), im.data(), n);
                for (size_t i = 0; i < n; i++) {
                    rot[i] = cf(re[i], im[i]);
                    xd[i] *= rot[i];
                }
            }
            for (int a = 0; a < n_ant; a++) {
                const std::vector<cf> own = gaussian_doppler_process(n, fs, p.doppler_spread_hz, rng);
                const float sr = static_cast<float>(std::sqrt(rho)), so = static_cast<float>(std::sqrt(1 - rho));
                float kl = 0.0f, kd = 1.0f;
                cf los(0, 0);
                if (!std::isnan(p.rician_k_db)) {
                    const double kk = std::pow(10.0, p.rician_k_db / 10);
                    los = std::polar(1.0f, static_cast<float>(rng.uniform(0, 2 * M_PI)));
                    kl = static_cast<float>(std::sqrt(kk / (kk + 1)));
                    kd = static_cast<float>(std::sqrt(1 / (kk + 1)));
                }
                for (size_t i = 0; i < n; i++) {
                    const cf z = kl * los + kd * (sr * common[i] + so * own[i]);
                    out[a][i] += amp * z * xd[i];
                    if (gain_pow) g[a][i] += amp * z * (rot.empty() ? cf(1, 0) : rot[i]);
                }
            }
        }
    }
    if (ch.qsb_depth_db > 0) {
        const std::vector<float> common = slow_lognormal(n, fs, ch.qsb_depth_db, ch.qsb_period_s, rng);
        for (int a = 0; a < n_ant; a++) {
            const std::vector<float> own = slow_lognormal(n, fs, ch.qsb_depth_db, ch.qsb_period_s, rng);
            for (size_t i = 0; i < n; i++) {
                const float q = std::sqrt(common[i] * own[i]);
                out[a][i] *= q;
                if (gain_pow) g[a][i] *= q;
            }
        }
    }
    if (gain_pow) {
        gain_pow->assign(n, 0.0f);
        for (int a = 0; a < n_ant; a++)
            for (size_t i = 0; i < n; i++) (*gain_pow)[i] += std::norm(g[a][i]) / static_cast<float>(n_ant);
    }
    return out;
}

// ============================================================================ receiver

namespace {

void noise_blanker(std::vector<float> &x, double k, double fs) {
    const size_t n = x.size();
    const size_t ref = std::max<size_t>(static_cast<size_t>(5.0e-3 * fs), 1);
    const size_t gate = std::max<size_t>(static_cast<size_t>(1.0e-3 * fs), 1);
    std::vector<double> c(n + 1, 0.0);
    for (size_t i = 0; i < n; i++) c[i + 1] = c[i] + static_cast<double>(x[i]) * x[i];
    const double rms0 = std::sqrt(c[std::min(ref, n)] / std::max<size_t>(std::min(ref, n), 1)) + 1e-12;
    std::vector<int> hit(n + 1, 0);    // prefix counts of hits
    for (size_t i = 0; i < n; i++) {
        double rms = rms0;
        if (i >= ref) rms = std::sqrt((c[i] - c[i - ref]) / ref) + 1e-12;
        hit[i + 1] = hit[i] + (std::fabs(x[i]) > k * rms ? 1 : 0);
    }
    for (size_t i = 0; i < n; i++) {
        const size_t hi = std::min(i + gate, n), lo = i >= gate / 2 ? i - gate / 2 : 0;
        if (hit[hi] - hit[lo] > 0) x[i] = 0.0f;
    }
}

void bandpass(std::vector<float> &x, double fs, double lo, double hi, double edge) {
    const size_t n = x.size(), m = next_pow2(n);
    thread_local FftwBuf<float> r;
    thread_local FftwBuf<cf> spec;
    r.resize(m);
    spec.resize(m / 2 + 1);
    std::copy(x.begin(), x.end(), r.data());
    std::fill(r.data() + n, r.data() + m, 0.0f);
    fft_r2c(r.data(), spec.data(), m);
    for (size_t i = 0; i <= m / 2; i++) {
        const double f = static_cast<double>(i) * fs / m;
        const double up = std::clamp((f - (lo - edge / 2)) / edge, 0.0, 1.0);
        const double dn = std::clamp(((hi + edge / 2) - f) / edge, 0.0, 1.0);
        const double mask = (0.5 - 0.5 * std::cos(M_PI * up)) * (0.5 - 0.5 * std::cos(M_PI * dn));
        spec[i] *= static_cast<float>(mask / m);
    }
    fft_c2r(spec.data(), r.data(), m);
    std::copy(r.data(), r.data() + n, x.begin());
}

void agc(std::vector<float> &x, double fs, const Receiver &cfg, int block = 8) {
    const size_t n = x.size(), nb = n / block;
    if (nb == 0) return;
    const double a_att = std::exp(-block / (fs * cfg.agc_attack_ms * 1e-3));
    const double a_dec = std::exp(-block / (fs * cfg.agc_decay_ms * 1e-3));
    const int hang = static_cast<int>(cfg.agc_hang_ms * 1e-3 * fs / block);
    std::vector<double> env(nb);
    auto peak = [&](size_t b) {
        float p = 0.0f;
        for (int j = 0; j < block; j++) p = std::max(p, std::fabs(x[b * block + j]));
        return static_cast<double>(p);
    };
    double e = peak(0);
    int h = 0;
    for (size_t b = 0; b < nb; b++) {
        const double v = peak(b);
        if (v > e) {
            e = a_att * e + (1 - a_att) * v;
            h = hang;
        } else if (h > 0) {
            h--;
        } else {
            e = a_dec * e + (1 - a_dec) * v;
        }
        env[b] = e;
    }
    const double max_gain = std::pow(10.0, cfg.agc_max_gain_db / 20);
    std::vector<double> gain(nb);
    for (size_t b = 0; b < nb; b++) gain[b] = std::min(cfg.agc_target / std::max(env[b], 1e-12), max_gain);
    // np.interp over the block centres, flat beyond them
    for (size_t i = 0; i < n; i++) {
        const double t = (static_cast<double>(i) - 0.5 * block) / block;
        double g;
        if (t <= 0) g = gain[0];
        else if (t >= static_cast<double>(nb - 1)) g = gain[nb - 1];
        else {
            const size_t j = static_cast<size_t>(t);
            const double f = t - j;
            g = gain[j] * (1 - f) + gain[j + 1] * f;
        }
        x[i] = static_cast<float>(x[i] * g);
    }
}

} // namespace

void receive(std::vector<float> &x, double fs, const Receiver &r) {
    if (!std::isnan(r.blanker_threshold) && r.blanker_threshold > 0) noise_blanker(x, r.blanker_threshold, fs);
    bandpass(x, fs, r.filter_low_hz, r.filter_high_hz, r.filter_edge_hz);
    if (r.agc) {
        agc(x, fs, r);
    } else {
        double s = 0, s2 = 0;
        for (float v : x) { s += v; s2 += static_cast<double>(v) * v; }
        const double mean = s / x.size(), sd = std::sqrt(std::max(s2 / x.size() - mean * mean, 0.0));
        const float g = static_cast<float>(r.agc_target / (sd * 3 + 1e-9));
        for (float &v : x) v *= g;
    }
    const float clip = std::isnan(r.clip_level) ? 1.0f : static_cast<float>(std::min(r.clip_level, 1.0));
    const double q = r.adc_bits > 0 ? std::pow(2.0, r.adc_bits - 1) : 0.0;
    for (float &v : x) {
        v = std::clamp(v, -clip, clip);
        if (q > 0) v = static_cast<float>(std::nearbyint(v * q) / q);
    }
}

// ============================================================================ features

int num_frames(size_t n_samples, const FeatureCfg &f) {
    const size_t pad = f.fft_length / 2;
    return static_cast<int>(1 + (n_samples + 2 * pad - f.fft_length) / f.hop_length);
}

void magnitudes(const float *audio, size_t n, const FeatureCfg &f, float *out) {
    spectrum(audio, n, f, out, nullptr, nullptr);
}

void spectrum(const float *audio, size_t n, const FeatureCfg &f, float *out, float *re_out, float *im_out) {
    const int N = f.fft_length, pad = N / 2, nb = f.bin_hi - f.bin_lo;
    const int frames = num_frames(n, f);
    // reflect padding as np.pad(mode="reflect")
    auto at = [&](int64_t i) -> float {
        const int64_t L = static_cast<int64_t>(n);
        if (i < 0) i = -i;
        if (i >= L) i = 2 * (L - 1) - i;
        return audio[i];
    };
    thread_local std::vector<float> wre, wim;     // window x basis: [bin][N], each bin contiguous
    thread_local int cached_N = 0, cached_lo = -1, cached_hi = -1;
    if (cached_N != N || cached_lo != f.bin_lo || cached_hi != f.bin_hi) {
        wre.assign(static_cast<size_t>(N) * nb, 0.0f);
        wim.assign(static_cast<size_t>(N) * nb, 0.0f);
        for (int b = 0; b < nb; b++)
            for (int i = 0; i < N; i++) {
                const double w = 0.5 - 0.5 * std::cos(2 * M_PI * i / N);     // np.hanning(N + 1)[:-1]
                const double ang = -2 * M_PI * static_cast<double>(i) * (f.bin_lo + b) / N;
                wre[static_cast<size_t>(b) * N + i] = static_cast<float>(w * std::cos(ang));
                wim[static_cast<size_t>(b) * N + i] = static_cast<float>(w * std::sin(ang));
            }
        cached_N = N, cached_lo = f.bin_lo, cached_hi = f.bin_hi;
    }
    std::vector<float> frame(N);
    for (int t = 0; t < frames; t++) {
        const int64_t s0 = static_cast<int64_t>(t) * f.hop_length - pad;
        const float *fr;
        if (s0 >= 0 && s0 + N <= static_cast<int64_t>(n)) {
            fr = audio + s0;
        } else {
            for (int i = 0; i < N; i++) frame[i] = at(s0 + i);
            fr = frame.data();
        }
        for (int b = 0; b < nb; b++) {
            const float *cr = wre.data() + static_cast<size_t>(b) * N, *ci = wim.data() + static_cast<size_t>(b) * N;
            float re = 0, im = 0;
#pragma omp simd reduction(+ : re, im)
            for (int i = 0; i < N; i++) {
                re += fr[i] * cr[i];
                im += fr[i] * ci[i];
            }
            out[static_cast<size_t>(t) * nb + b] = std::sqrt(re * re + im * im);
            if (re_out) {
                re_out[static_cast<size_t>(t) * nb + b] = re;
                im_out[static_cast<size_t>(t) * nb + b] = im;
            }
        }
    }
}

void normalize_running(const float *mag, int frames, int nb, const FeatureCfg &f, float *out) {
    const double fps = static_cast<double>(f.fs) / f.hop_length;
    const int W = std::max(1, static_cast<int>(std::lround(f.running_s * fps)));
    const int warm = std::max(1, static_cast<int>(std::lround(f.warm_s * fps)));
    const double r_hi = std::sqrt(-2.0 * std::log(1.0 - f.quantile)), r_lo = std::sqrt(-2.0 * std::log(1.0 - f.floor_q));
    std::vector<float> buf(static_cast<size_t>(W) * nb);
    float *gain = out + static_cast<size_t>(frames) * nb;
    float noise = 1.0f, g = 0.0f;
    for (int t = 0; t < frames; t++) {
        if (t % std::max(1, f.update_frames) != 0) {
            for (int b = 0; b < nb; b++) {
                const size_t i = static_cast<size_t>(t) * nb + b;
                out[i] = std::log1p(mag[i] / noise);
                gain[i] = g;
            }
            continue;
        }
        const int hi = std::min(frames, std::max(t + 1, warm)), lo = std::max(0, hi - W);
        const size_t cnt = static_cast<size_t>(hi - lo) * nb;
        buf.assign(mag + static_cast<size_t>(lo) * nb, mag + static_cast<size_t>(hi) * nb);
        const float peak = *std::max_element(buf.begin(), buf.end());
        const size_t qh = static_cast<size_t>(std::floor(f.quantile * (cnt - 1)));
        const size_t ql = static_cast<size_t>(std::floor(f.floor_q * (cnt - 1)));
        std::nth_element(buf.begin(), buf.begin() + qh, buf.end());
        const float vh = buf[qh];
        std::nth_element(buf.begin(), buf.begin() + ql, buf.begin() + qh);
        const float vl = buf[ql];
        noise = static_cast<float>(std::max({vh / r_hi, peak * 1e-3, 1e-5}));
        const float floor_ = static_cast<float>(std::max(vl / r_lo, 1e-5));
        g = std::log(noise / floor_);
        for (int b = 0; b < nb; b++) {
            const size_t i = static_cast<size_t>(t) * nb + b;
            out[i] = std::log1p(mag[i] / noise);
            gain[i] = g;
        }
    }
}

void features(const float *audio, size_t n, const FeatureCfg &f, float *out) {
    if (f.short_win > 0) return features_multires(audio, n, f, out);
    const int nb = f.bin_hi - f.bin_lo, frames = num_frames(n, f);
    if (f.norm == 1 && f.repr != 0) throw std::invalid_argument("coherent input (repr) needs the window norm");
    if (f.norm == 1) {
        std::vector<float> mag(static_cast<size_t>(frames) * nb);
        magnitudes(audio, n, f, mag.data());
        normalize_running(mag.data(), frames, nb, f, out);
        return;
    }
    const size_t cnt = static_cast<size_t>(frames) * nb;
    std::vector<float> zre, zim;
    if (f.repr != 0) {
        zre.resize(cnt);
        zim.resize(cnt);
        spectrum(audio, n, f, out, zre.data(), zim.data());
    } else {
        magnitudes(audio, n, f, out);
    }
    // noise_q90_log1p over the window
    std::vector<float> sorted(out, out + cnt);
    const size_t qi = static_cast<size_t>(std::floor(f.quantile * (cnt - 1)));
    std::nth_element(sorted.begin(), sorted.begin() + qi, sorted.end());
    const float qv = sorted[qi];
    const float peak = *std::max_element(out, out + cnt);
    const double rayleigh = std::sqrt(-2.0 * std::log(1.0 - f.quantile));
    const float noise = static_cast<float>(std::max({qv / rayleigh, peak * 1e-3, 1e-5}));
    for (size_t i = 0; i < cnt; i++) {
        const float mag = out[i];
        out[i] = std::log1p(mag / noise);
        if (f.repr == 1) {        // log-polar: the compressed magnitude with the phase
            const float s = mag > 0 ? out[i] / mag : 0.0f;
            out[cnt + i] = zre[i] * s;
            out[2 * cnt + i] = zim[i] * s;
        } else if (f.repr == 2) { // linear, on the noise's scale
            out[cnt + i] = zre[i] / noise;
            out[2 * cnt + i] = zim[i] / noise;
        }
    }
}

// ============================================================================ scene

double snr_to_amplitude(double snr500_db, double fs) {
    const double n0 = 2.0 / fs;
    return std::sqrt(2.0 * std::pow(10.0, snr500_db / 10) * n0 * 500.0);
}

// join targets (Scene::join_targets), kept out of line: the hot rendering code keeps its code generation (byte-identical
// default scenes: with -march=native, inlining changes where multiply-adds are fused)
__attribute__((noinline)) void join_truth(const std::string &text, const std::vector<size_t> &coded, const Keying &k,
                                          int64_t pre, int first, int last, StationTruth *truth) {
    for (int j = first; j <= last; j++) {
        if (j > first && text.find(' ', coded[j - 1]) > coded[j]) {   // a letter gap (not a word gap): 0
            truth->join_gap.push_back({k.spans[j - 1].b - pre, k.spans[j].a - pre});
            truth->join_val.push_back(0.0f);
        }
        const char *pl = prosign_letters(text[coded[j]]);
        if (!pl) continue;
        // inside a prosign: the gap after its first letter's elements (the key-down gate's onsets in the span)
        const int e1 = static_cast<int>(std::char_traits<char>::length(morse_code(pl[0])));
        int marks = 0;
        int64_t gap_a = -1;
        for (int64_t q = k.spans[j].a; q < k.spans[j].b && q + 1 < static_cast<int64_t>(k.gate.size()); q++) {
            if (k.gate[q] && !k.gate[q + 1] && ++marks == e1) gap_a = q + 1;
            if (gap_a >= 0 && !k.gate[q] && k.gate[q + 1]) {
                truth->join_gap.push_back({gap_a - pre, q + 1 - pre});
                truth->join_val.push_back(1.0f);
                break;
            }
        }
    }

}

std::string render_station(const Station &st, const Scene &sc, Rng &rng, std::vector<std::vector<float>> &out,
                           StationTruth *truth) {
    const int fs = sc.fs;
    const int64_t n = std::lround(sc.duration_s * fs);
    std::string text = st.text;
    if (st.fit) text = fit_text(text, st.style, std::max(sc.duration_s - st.lead_s - 0.4, 0.5), st.random_trim ? &rng : nullptr);
    const int64_t pre = std::lround(std::max(-st.lead_s, 0.0) * fs);
    const double lead = std::max(st.lead_s, 0.0);
    Keying k = key_text(text, st.style, fs, rng, lead, sc.duration_s + static_cast<double>(pre) / fs);
    if (st.fit) {   // the estimate can be off for ragged keying: drop characters that run past the end
        int64_t end_limit = n - static_cast<int64_t>(0.15 * fs);
        if (sc.trunc_rule)   // a fitted text ends with a word space (>= 5 dits: a complete last word)
            end_limit = std::min(end_limit, n - static_cast<int64_t>(5.5 * 1.2 / st.style.wpm * fs));
        while (!k.spans.empty() && k.spans.back().b > end_limit) {
            text.pop_back();
            while (!text.empty() && text.back() == ' ') text.pop_back();
            k = key_text(text, st.style, fs, rng, lead, sc.duration_s);
        }
        if (!std::isnan(st.end_margin_s) && !k.spans.empty()) {   // end-edge clip: shift the keying to the end
            const int64_t shift = n - static_cast<int64_t>(std::lround(st.end_margin_s * fs)) - k.spans.back().b;
            if (shift > 0) {
                const size_t L = k.envelope.size(), sh = static_cast<size_t>(std::min<int64_t>(shift, static_cast<int64_t>(L)));
                k.envelope.insert(k.envelope.begin(), sh, 0.0f);
                k.envelope.resize(L);
                k.gate.insert(k.gate.begin(), sh, 0);
                k.gate.resize(L);
                k.keydown_age.insert(k.keydown_age.begin(), sh, 1e9f);
                k.keydown_age.resize(L);
                for (auto &sp : k.spans) { sp.a += shift; sp.b += shift; }
            }
        }
    }
    // the label: characters wholly inside the window, with the text's word spacing
    std::vector<size_t> char_pos;
    for (size_t i = 0; i < text.size(); i++) if (text[i] != ' ') char_pos.push_back(i);
    int first = -1, last = -1;
    for (size_t j = 0; j < k.spans.size(); j++) {
        if (k.spans[j].a >= pre && k.spans[j].b <= pre + n) {
            if (first < 0) first = static_cast<int>(j);
            last = static_cast<int>(j);
        }
    }
    // spans are in character order and one per coded character, as char_pos for coded text
    std::vector<size_t> coded;
    for (size_t i = 0; i < text.size(); i++) if (text[i] != ' ' && morse_code(text[i])) coded.push_back(i);
    if (truth && sc.trunc_rule) {
        // the truncation rule (Scene::trunc_rule): silence to the window edge, or to the visible end of a cut
        // neighbour, < 2 dits: the character may be the rest of a cut one (not labelled); < 5 dits: the word may
        // have begun (ended) outside the window (truncated)
        const double dit = 1.2 / st.style.wpm * fs;
        const int64_t W0 = pre, W1 = pre + n;
        const int ns = static_cast<int>(k.spans.size());
        int f2 = -1, l2 = -1;
        double sil0 = 0, sil1 = 0;
        for (int j = 0; j < ns; j++) {
            const Span &sp = k.spans[j];
            if (sp.b <= W0) continue;                       // wholly before the window
            if (sp.a < W0 || sp.b > W1) {                   // cut by an edge
                if (sp.a >= W1 || sp.b > W1) break;
                continue;
            }
            const int64_t prev = (j > 0 && k.spans[j - 1].b > W0) ? k.spans[j - 1].b : W0;
            const double sil = static_cast<double>(sp.a - prev);
            if (sil < 2.0 * dit) continue;
            f2 = j; sil0 = sil;
            break;
        }
        for (int j = ns - 1; j >= 0; j--) {
            const Span &sp = k.spans[j];
            if (sp.a >= W1) continue;                       // wholly after the window
            if (sp.a < W0 || sp.b > W1) {
                if (sp.b <= W0 || sp.a < W0) break;
                continue;
            }
            const int64_t next = (j + 1 < ns && k.spans[j + 1].a < W1) ? k.spans[j + 1].a : W1;
            const double sil = static_cast<double>(next - sp.b);
            if (sil < 2.0 * dit) continue;
            l2 = j; sil1 = sil;
            break;
        }
        if (f2 >= 0 && l2 >= f2) {
            first = f2; last = l2;
            truth->trunc_start = sil0 < 5.0 * dit ? 1 : 0;
            truth->trunc_end = sil1 < 5.0 * dit ? 1 : 0;
            int fe = first, ls = last;                      // the first word's last / the last word's first span
            while (fe < last && text.find(' ', coded[fe]) > coded[fe + 1]) fe++;
            while (ls > first && text.find(' ', coded[ls - 1]) > coded[ls]) ls--;
            truth->first_word_end = k.spans[fe].b - pre;
            truth->last_word_start = k.spans[ls].a - pre;
        } else {
            first = last = -1;
        }
    }
    if (truth && sc.join_targets && first >= 0) join_truth(text, coded, k, pre, first, last, truth);
    std::string label;
    if (first >= 0) {
        const size_t i0 = coded[first], i1 = coded[last];
        bool sp = false;
        for (size_t i = i0; i <= i1; i++) {
            if (text[i] == ' ') { sp = true; continue; }
            if (sp && !label.empty()) label += ' ';
            sp = false;
            label += text[i];
        }
    }
    // the carrier: pitch, drift, chirp, phase noise; hum on the envelope
    std::vector<cf> x(static_cast<size_t>(n));
    double phase = rng.uniform(0, 2 * M_PI);
    const double hum_ph = st.tx.hum_depth != 0.0 ? rng.uniform(0, 6.3) : 0.0;
    double pn = 0.0;
    const double pn_sd = st.tx.phase_noise_hz / std::sqrt(static_cast<double>(fs));
    std::vector<float> ph(static_cast<size_t>(n)), am(static_cast<size_t>(n)), re(static_cast<size_t>(n)),
        im(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        const double t = static_cast<double>(i) / fs;
        double f = st.pitch_hz + st.tx.drift_hz_s * (t - 0.5 * sc.duration_s);
        const size_t ki = static_cast<size_t>(i + pre);
        if (st.tx.chirp_hz != 0.0) f += st.tx.chirp_hz * std::exp(-k.keydown_age[ki] / (st.tx.chirp_tau_ms * 1e-3));
        if (st.tx.step_hz != 0.0 && t >= st.tx.step_t) f += st.tx.step_hz;
        if (st.tx.phase_reset && k.keydown_age[ki] == 0.0f) phase = rng.uniform(0, 2 * M_PI);
        if (st.tx.phase_noise_hz != 0.0) {
            pn += rng.normal() * pn_sd;
            f += pn;
        }
        phase += 2 * M_PI * f / fs;           // np.cumsum: the first sample already advanced
        double env = k.envelope[ki];
        if (st.tx.hum_depth != 0.0) env *= 1 + st.tx.hum_depth * std::sin(2 * M_PI * 100 * t + hum_ph);
        ph[static_cast<size_t>(i)] = static_cast<float>(wrap_pi(phase));
        am[static_cast<size_t>(i)] = static_cast<float>(env);
    }
    polar_array(ph.data(), am.data(), re.data(), im.data(), static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) x[static_cast<size_t>(i)] = cf(re[static_cast<size_t>(i)], im[static_cast<size_t>(i)]);
    const auto y = apply_channel(x, fs, st.channel, sc.n_ant, rng, truth ? &truth->gain_pow : nullptr);
    if (truth) truth->gate.assign(k.gate.begin() + pre, k.gate.begin() + pre + n);
    const float amp = static_cast<float>(snr_to_amplitude(st.snr_db, fs));
    for (int a = 0; a < sc.n_ant; a++)
        for (int64_t i = 0; i < n; i++) out[a][static_cast<size_t>(i)] += amp * y[a][static_cast<size_t>(i)].real();
    return label;
}

__attribute__((noinline)) void join_frames(const StationTruth &truth, int64_t hop, Rendered &r) {
    // letter junctions: the frames whose centre lies in the gap, at least the nearest
    r.joined.assign(static_cast<size_t>(r.out_frames), std::nanf(""));
    for (size_t q = 0; q < truth.join_gap.size(); q++) {
        const int64_t a = truth.join_gap[q][0], b = truth.join_gap[q][1];
        const int64_t mid = (a + b) / 2;
        const int tn = static_cast<int>(std::lround(static_cast<double>(mid) / hop));
        if (tn >= 0 && tn < r.out_frames) r.joined[tn] = truth.join_val[q];
        for (int t = std::max<int64_t>(0, a / hop); t < r.out_frames && t * hop <= b; t++)
            if (t * hop >= a) r.joined[t] = truth.join_val[q];
    }
}

Rendered render_scene(const Scene &sc, uint64_t seed, const FeatureCfg &f, bool keep_audio) {
    Rng rng(seed);
    const size_t n = static_cast<size_t>(std::lround(sc.duration_s * sc.fs));
    std::vector<std::vector<float>> audio(static_cast<size_t>(sc.n_ant), std::vector<float>(n));
    for (auto &ch : audio)
        for (float &v : ch) v = static_cast<float>(rng.normal());
    for (size_t a = 0; a < sc.bed.size() && a < audio.size(); a++)   // a recorded bed in place of the white floor
        std::copy(sc.bed[a], sc.bed[a] + n, audio[a].begin());        // (drawn all the same: the rest of the
                                                                      // scene's randomness stays as without it)
    Rendered r;
    StationTruth truth;
    if (sc.has_target) r.label = render_station(sc.target, sc, rng, audio, &truth);
    for (const Station &st : sc.qrm) render_station(st, sc, rng, audio);
    add_noise(audio, sc.fs, sc.noise, rng);
    for (auto &ch : audio) receive(ch, sc.fs, sc.receiver);
    r.frames = num_frames(n, f);
    r.bins = f.bin_hi - f.bin_lo;
    r.channels = sc.n_ant * f.channels();
    r.feats.resize(static_cast<size_t>(r.channels) * r.frames * r.bins);
    for (int a = 0; a < sc.n_ant; a++)
        features(audio[a].data(), n, f, r.feats.data() + static_cast<size_t>(a) * f.channels() * r.frames * r.bins);
    // per output frame (stride 2): the key-down share of its 2 hops, the SNR over ~100 ms around it
    r.out_frames = (r.frames - 1) / 2 + 1;
    r.key.assign(static_cast<size_t>(r.out_frames), 0.0f);
    r.snr.assign(static_cast<size_t>(r.out_frames), std::nanf(""));
    if (sc.has_target) {
        const int64_t hop = 2 * f.hop_length, half = hop / 2, smooth = static_cast<int64_t>(0.05 * sc.fs);
        const int64_t N = static_cast<int64_t>(n);
        std::vector<double> cg(n + 1, 0.0), cp(n + 1, 0.0);     // prefix sums: gate, gain
        for (size_t i = 0; i < n; i++) {
            cg[i + 1] = cg[i] + truth.gate[i];
            cp[i + 1] = cp[i] + truth.gain_pow[i];
        }
        for (int t = 0; t < r.out_frames; t++) {
            const int64_t c = static_cast<int64_t>(t) * hop;
            int64_t a = std::max<int64_t>(c - half, 0), b = std::min<int64_t>(c + half, N);
            if (b > a) r.key[t] = static_cast<float>((cg[b] - cg[a]) / static_cast<double>(b - a));
            a = std::max<int64_t>(c - smooth, 0), b = std::min<int64_t>(c + smooth, N);
            const double gp = b > a ? (cp[b] - cp[a]) / static_cast<double>(b - a) : 1.0;
            r.snr[t] = static_cast<float>(sc.target.snr_db + 10.0 * std::log10(std::max(gp, 1e-6)));
        }
    }
    if (sc.join_targets) join_frames(truth, 2 * f.hop_length, r);
    if (sc.trunc_rule) {        // word-completeness targets on the first / last word's frames (Rendered)
        r.trunc_s.assign(static_cast<size_t>(r.out_frames), std::nanf(""));
        r.trunc_e.assign(static_cast<size_t>(r.out_frames), std::nanf(""));
        if (sc.has_target && truth.trunc_start >= 0) {
            const int64_t hop = 2 * f.hop_length;
            for (int t = 0; t < r.out_frames; t++) {
                const int64_t c = static_cast<int64_t>(t) * hop;
                if (c <= truth.first_word_end) r.trunc_s[t] = static_cast<float>(truth.trunc_start);
                if (c >= truth.last_word_start) r.trunc_e[t] = static_cast<float>(truth.trunc_end);
            }
        }
    }
    if (keep_audio) {
        r.audio.reserve(sc.n_ant * n);
        for (auto &ch : audio) r.audio.insert(r.audio.end(), ch.begin(), ch.end());
    }
    return r;
}

} // namespace csim

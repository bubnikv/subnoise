// sampler.cpp — see sampler.h. Ranges and weights are scene.py's, morse.py's random_style, channel.py's
// presets and random_channel, receiver.py's random_receiver. Part of subnoise.
#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "text.h"

namespace csim {
namespace {

constexpr double kImpairmentWeight[kNumImpairments] = {3.0, 1.0, 0.5, 0.3, 1.0, 1.0, 0.8, 0.5, 1.0, 0.6, 0.3, 0.6};
constexpr double kMeanImpairments = 1.6;
constexpr int kMaxImpairments = 4;
constexpr double kEasySnrFloor = 10.0;
constexpr double kWpmLo = 8.0, kWpmHi = 50.0;

double log_uniform(Rng &rng, double a, double b) { return std::exp(rng.uniform(std::log(a), std::log(b))); }

int64_t poisson(Rng &rng, double lam) {
    const double L = std::exp(-lam);
    int64_t k = 0;
    double p = 1.0;
    while (true) {
        p *= rng.uniform();
        if (p <= L) return k;
        k++;
    }
}

size_t weighted(Rng &rng, const double *w, size_t n) {
    double tot = 0;
    for (size_t i = 0; i < n; i++) tot += w[i];
    double u = rng.uniform() * tot;
    for (size_t i = 0; i < n; i++) {
        u -= w[i];
        if (u < 0) return i;
    }
    return n - 1;
}

double sign(Rng &rng) { return rng.uniform() < 0.5 ? -1.0 : 1.0; }

// channel.py PRESETS (with the pathsim PR 5 corrections) and PRESET_WEIGHTS
struct Preset { const char *name; double w; Channel ch; };

Channel two(double delay_ms, double spread, double shift0 = 0.0, double shift1 = 0.0) {
    Channel c;
    Path a, b;
    a.delay_ms = 0.0, a.doppler_spread_hz = spread, a.doppler_shift_hz = shift0;
    b.delay_ms = delay_ms, b.doppler_spread_hz = spread, b.doppler_shift_hz = shift1;
    c.paths = {a, b};
    return c;
}

const std::vector<Preset> &presets() {
    static const std::vector<Preset> v = [] {
        std::vector<Preset> p;
        p.push_back({"static", 0.10, Channel()});
        p.push_back({"ccir_doppler", 0.03, two(0.5, 0.2, 10.0, 5.0)});
        p.push_back({"ccir_flutter", 0.05, two(0.5, 10.0)});
        p.push_back({"ccir_good", 0.08, two(0.5, 0.1)});
        p.push_back({"ccir_moderate", 0.10, two(1.0, 0.5)});
        p.push_back({"ccir_poor", 0.10, two(2.0, 1.0)});
        p.push_back({"lowlat_quiet", 0.04, two(0.5, 0.5)});
        p.push_back({"lowlat_moderate", 0.05, two(2.0, 1.5)});
        p.push_back({"lowlat_disturbed", 0.04, two(6.0, 10.0)});
        p.push_back({"midlat_quiet", 0.05, two(0.5, 0.1)});
        p.push_back({"midlat_moderate", 0.06, two(1.0, 0.5)});
        p.push_back({"midlat_disturbed", 0.07, two(2.0, 1.0)});
        p.push_back({"midlat_disturbed_nvis", 0.04, two(7.0, 1.0)});
        p.push_back({"highlat_quiet", 0.03, two(1.0, 0.5)});
        p.push_back({"highlat_moderate", 0.05, two(3.0, 10.0)});
        p.push_back({"highlat_disturbed", 0.03, two(7.0, 30.0)});
        Channel nvis;
        Path n0, n1;
        n0.doppler_spread_hz = 0.2, n0.rician_k_db = 6.0;
        n1.delay_ms = 1.0, n1.doppler_spread_hz = 0.5, n1.gain_db = -6.0;
        nvis.paths = {n0, n1};
        p.push_back({"nvis_rician", 0.05, nvis});
        Channel aur;
        Path a0, a1;
        a0.doppler_spread_hz = 50.0, a0.doppler_shift_hz = 5.0;
        a1.delay_ms = 2.0, a1.doppler_spread_hz = 40.0, a1.gain_db = -3.0;
        aur.paths = {a0, a1};
        p.push_back({"auroral_buzz", 0.03, aur});
        return p;
    }();
    return v;
}

Tx random_tx(Rng &rng, uint32_t kinds) {
    Tx tx;
    if (kinds & (1u << kDrift)) tx.drift_hz_s = sign(rng) * log_uniform(rng, 0.05, 2.5);
    if (kinds & (1u << kChirp)) {
        tx.chirp_hz = std::clamp(rng.normal(0, 15), -40.0, 40.0);
        tx.chirp_tau_ms = rng.uniform(5, 80);
    }
    if (kinds & (1u << kTxMisc)) {
        if (rng.uniform() < 0.5) tx.hum_depth = rng.uniform(0.05, 0.4);
        else tx.phase_noise_hz = rng.uniform(0.5, 5);
    }
    return tx;
}

// Run-together prosigns in a message (SamplerCfg::p_prosign): the words SK KN AR BK AS BT mostly sent as one
// symbol (sim.h prosign_letters), and after one word in five a prosign (<BT> and <AR> most often, rarely <SN> / <HH>)
std::string with_prosigns(const std::string &text, Rng &rng, double word_rate) {
    std::vector<std::string> w;
    {
        std::string cur;
        for (char c : text) {
            if (c == ' ') { if (!cur.empty()) w.push_back(cur); cur.clear(); } else cur += c;
        }
        if (!cur.empty()) w.push_back(cur);
    }
    static const char *const pairs[][2] = {{"SK", "*"}, {"KN", "("}, {"AR", "+"}, {"BK", "#"}, {"AS", "&"}, {"BT", "="}};
    for (auto &x : w)
        for (const auto &p : pairs)
            if (x == p[0] && rng.uniform() < 0.8) x = p[1];
    // throughout the text (fitting it to the window keeps only part of it): after each word, one in five
    std::vector<std::string> o;
    static const char *const pool[] = {"=", "=", "=", "+", "+", "*", "(", "&", "#", "!", "%"};
    for (const auto &x : w) {
        o.push_back(x);
        if (rng.uniform() < word_rate) o.push_back(pool[rng.integers(11)]);
    }
    w.swap(o);
    std::string out;
    for (size_t i = 0; i < w.size(); i++) out += (i ? " " : "") + w[i];
    return out;
}

Receiver benign_receiver(Rng &rng, double pitch, double p_agc) {
    Receiver r;
    const double bw = log_uniform(rng, 250, 2700);
    r.filter_low_hz = std::max(50.0, pitch - bw * rng.uniform(0.3, 0.7));
    r.filter_high_hz = std::max(r.filter_low_hz + bw, pitch + 100);
    r.filter_edge_hz = rng.uniform(20, 150);
    r.agc = rng.uniform() < p_agc;
    r.agc_attack_ms = rng.uniform(1, 10);
    r.agc_decay_ms = log_uniform(rng, 150, 2000);
    const double hang = rng.uniform(50, 500);
    r.agc_hang_ms = rng.uniform() < 0.5 ? 0.0 : hang;
    r.agc_max_gain_db = rng.uniform(40, 90);
    r.clip_level = kNaN;
    r.adc_bits = rng.uniform() < 2.0 / 3.0 ? 16 : 24;
    r.blanker_threshold = kNaN;
    return r;
}

Receiver harsh_receiver(Rng &rng, double pitch, double fs, double p_agc) {   // random_receiver(), then maybe a narrow filter
    Receiver r;
    const double bw = log_uniform(rng, 100, 2700);
    const double lo = std::max(50.0, pitch - bw * rng.uniform(0.3, 0.7));
    const double hi = std::min(fs / 2 - 50, lo + bw);
    r.filter_low_hz = lo;
    r.filter_high_hz = std::max(hi, pitch + 40);
    r.filter_edge_hz = rng.uniform(10, 150);
    r.agc = rng.uniform() < 0.8;   // random_receiver's draw; the AGC itself by p_agc below
    r.agc_attack_ms = rng.uniform(0.5, 10);
    r.agc_decay_ms = log_uniform(rng, 50, 2000);
    const double hang = rng.uniform(50, 500);
    r.agc_hang_ms = rng.uniform() < 0.5 ? 0.0 : hang;
    r.agc_max_gain_db = rng.uniform(30, 90);
    r.clip_level = rng.uniform() < 0.3 ? rng.uniform(0.5, 3.0) : kNaN;
    static const int bits[] = {8, 10, 12, 16, 16, 24};
    r.adc_bits = bits[rng.integers(6)];
    r.blanker_threshold = rng.uniform() < 0.15 ? rng.uniform(3, 8) : kNaN;
    r.agc = rng.uniform() < p_agc;
    if (rng.uniform() < 0.4) {
        const double nbw = rng.uniform(100, 300);
        r.filter_low_hz = pitch - nbw * rng.uniform(0.35, 0.65);
        r.filter_high_hz = r.filter_low_hz + nbw;
    }
    return r;
}

} // namespace

Style random_style(Rng &rng, double wpm_lo, double wpm_hi) {
    Style s;
    s.wpm = log_uniform(rng, wpm_lo, wpm_hi);
    static const double kp[] = {0.6, 0.15, 0.2, 0.05};   // paddle, bug, straight, cootie
    s.keyer = static_cast<int>(weighted(rng, kp, 4));
    if (s.keyer == kPaddle) {
        s.jitter = rng.uniform(0.0, 0.04);
        s.weight = rng.uniform(2.8, 3.4);
        s.char_gap = rng.uniform(2.6, 4.0);
        s.word_gap = rng.uniform(5.5, 9.0);
    } else if (s.keyer == kBug) {
        s.jitter = rng.uniform(0.06, 0.18);
        s.weight = rng.uniform(2.8, 4.5);
        s.dit_ratio = rng.uniform(0.8, 1.3);
        s.char_gap = rng.uniform(2.5, 5.0);
        s.word_gap = rng.uniform(5.0, 11.0);
    } else {
        s.jitter = rng.uniform(0.08, 0.28);
        s.weight = rng.uniform(2.4, 4.5);
        s.dit_ratio = rng.uniform(0.8, 1.4);
        s.element_gap = rng.uniform(0.7, 1.4);
        s.char_gap = rng.uniform(2.3, 5.5);
        s.word_gap = rng.uniform(5.0, 12.0);
        s.wpm = std::min(s.wpm, 28.0);
    }
    s.word_gap = std::max(s.word_gap, 1.6 * s.char_gap);
    s.speed_drift = s.keyer != kPaddle ? rng.uniform(0.0, 0.08) : rng.uniform(0.0, 0.02);
    s.rise_ms = log_uniform(rng, 0.3, 10.0);
    static const double rp[] = {0.6, 0.3, 0.1};          // cosine, Blackman-Harris, hard
    s.ramp = static_cast<int>(weighted(rng, rp, 3));
    s.on_off_imbalance = std::clamp(rng.normal(0, 0.1), -0.35, 0.35);
    return s;
}

Channel random_channel(Rng &rng) {
    const auto &ps = presets();
    std::vector<double> w;
    for (const auto &p : ps) w.push_back(p.w);
    Channel m = ps[weighted(rng, w.data(), w.size())].ch;
    for (Path &p : m.paths) {
        p.doppler_spread_hz *= std::exp(rng.normal(0, 0.5));
        p.delay_ms *= rng.uniform(0.5, 1.5);
        p.gain_db += rng.normal(0, 2);
        p.doppler_shift_hz += rng.normal(0, 0.3);
    }
    if (rng.uniform() < 0.06) {   // a long-delay echo (round the world, long path, backscatter)
        Path e;
        e.delay_ms = rng.uniform(20, 140);
        e.doppler_spread_hz = rng.uniform(0.5, 5);
        e.gain_db = rng.uniform(-15, -3);
        m.paths.push_back(e);
    }
    if (rng.uniform() < 0.5) {
        m.qsb_depth_db = rng.uniform(1, 10);
        m.qsb_period_s = log_uniform(rng, 3, 60);
    }
    m.antenna_correlation = rng.uniform(0.0, 0.9);
    return m;
}

Scene random_scene(Rng &rng, double difficulty, const SamplerCfg &cfg, uint32_t *kinds_out) {
    const double d = std::clamp(difficulty, 0.0, 1.0);
    Scene sc;
    sc.duration_s = cfg.duration_s;
    sc.n_ant = cfg.n_ant;
    // K impairments without replacement, by weight, among the allowed ones
    double w[kNumImpairments];
    for (uint32_t i = 0; i < kNumImpairments; i++) w[i] = (cfg.allowed >> i) & 1u ? kImpairmentWeight[i] : 0.0;
    int64_t k = std::min<int64_t>(poisson(rng, kMeanImpairments * d), kMaxImpairments);
    uint32_t kinds = 0;
    for (int64_t j = 0; j < k; j++) {
        double tot = 0;
        for (double x : w) tot += x;
        if (tot <= 0) break;
        const size_t i = weighted(rng, w, kNumImpairments);
        kinds |= 1u << i;
        w[i] = 0.0;
    }
    if (kinds_out) *kinds_out = kinds;
    auto has = [&](Impairment i) { return (kinds >> i) & 1u; };

    const double lo = kEasySnrFloor + (cfg.snr_lo - kEasySnrFloor) * d, hi = cfg.snr_hi;
    Station &t = sc.target;
    t.style = random_style(rng, kWpmLo, kWpmHi);
    if (cfg.p_fast > 0 && rng.uniform() < cfg.p_fast) {   // contest speeds (station study: 44 % >= 30 WPM)
        t.style.wpm = log_uniform(rng, 24.0, 45.0);
        if (t.style.keyer == kStraight || t.style.keyer == kCootie) t.style.wpm = std::min(t.style.wpm, 28.0);
    }
    t.pitch_hz = cfg.center_hz + rng.uniform(-6.25, 6.25);   // the residual after a skimmer centres the tile
    t.snr_db = rng.uniform(lo, hi);
    if (has(kFading)) t.channel = random_channel(rng);
    t.tx = random_tx(rng, kinds);
    t.lead_s = rng.uniform(0.05, 2.0);
    t.text = random_message(rng);
    t.random_trim = true;
    if (cfg.p_pauses > 0 && rng.uniform() < cfg.p_pauses) {   // long pauses at some word gaps
        t.style.pause_prob = rng.uniform(0.1, 0.4);
        t.style.pause_min_s = 1.0;
        t.style.pause_max_s = 6.0;
    }
    const bool broad = cfg.p_broad > 0 && rng.uniform() < cfg.p_broad;
    if (broad) t.text = broad_message(rng);
    if (cfg.p_short > 0 && rng.uniform() < cfg.p_short) {   // one short transmission, anywhere, noise around it
        t.text = broad ? broad_short_message(rng) : short_message(rng);
        t.random_trim = false;
        const double room = cfg.duration_s - estimate_duration(t.text, t.style) - 0.5;
        t.lead_s = rng.uniform(0.05, std::max(0.1, room));
    }
    if (cfg.p_prosign > 0 && rng.uniform() < cfg.p_prosign) t.text = with_prosigns(t.text, rng, cfg.prosign_word);
    if (cfg.p_edge > 0 && rng.uniform() < cfg.p_edge) {   // clips cut tight: the first mark at the start, or the
        if (rng.uniform() < 0.5) t.lead_s = rng.uniform(0.0, 0.03);         // last mark at the end of the window
        else t.end_margin_s = rng.uniform(0.0, 0.03);
    }
    if (cfg.p_phase > 0 && rng.uniform() < cfg.p_phase) {   // phase impairments (scene.py)
        const bool reset = rng.uniform() < 0.35, wander = rng.uniform() < 0.5, step = rng.uniform() < 0.3;
        t.tx.phase_reset = reset;
        if (wander || !(reset || step)) t.tx.phase_noise_hz = std::max(t.tx.phase_noise_hz, log_uniform(rng, 0.1, 3.0));
        if (step) {
            t.tx.step_hz = sign(rng) * rng.uniform(2.0, 8.0);
            t.tx.step_t = rng.uniform(1.0, cfg.duration_s - 1.0);
        }
    }
    if (cfg.p_farnsworth > 0 && rng.uniform() < cfg.p_farnsworth) {   // Farnsworth (scene.py): fast characters,
        t.style.wpm = rng.uniform(15.0, 25.0);                          // stretched gaps; the whole transmission or
        t.style.farnsworth_wpm = rng.uniform(5.0, std::min(15.0, t.style.wpm - 3.0));   // (40 %) a share of whole words
        t.style.farnsworth_word_prob = rng.uniform() < 0.6 ? 1.0 : rng.uniform(0.2, 0.6);
    }
    if (has(kCut)) {   // characters cut at either edge are not labelled
        t.fit = false;
        t.lead_s = rng.uniform(-3.0, 1.0);
    }
    if (cfg.p_trunc > 0 && rng.uniform() < cfg.p_trunc) {   // the window cuts across the transmission anywhere
        t.fit = false;                                       // (trunc_rule labels it: truncated characters
        t.lead_s = rng.uniform(-5.0, 0.6);                   // dropped, truncated words flagged)
    }
    sc.trunc_rule = cfg.trunc_rule;
    sc.join_targets = cfg.p_prosign > 0;
    sc.has_target = !(rng.uniform() < cfg.p_empty);

    auto other = [&](double off, double snr) {
        Station s;
        s.style = random_style(rng, 8, 45);
        s.pitch_hz = std::clamp(cfg.center_hz + off, 150.0, sc.fs / 2.0 - 100);
        s.snr_db = snr;
        s.channel = random_channel(rng);
        s.lead_s = rng.uniform() < 0.7 ? rng.uniform(-6, cfg.duration_s - 1) : rng.uniform(0, 3);
        s.fit = false;
        s.text = random_message(rng);
        sc.qrm.push_back(std::move(s));
    };
    if (has(kQrmNear))
        for (int64_t i = 0, n = 1 + rng.integers(2); i < n; i++) other(sign(rng) * rng.uniform(25, 150), t.snr_db + rng.normal(0, 8));
    if (has(kQrmFar))
        for (int64_t i = 0, n = 1 + rng.integers(4); i < n; i++) other(sign(rng) * rng.uniform(150, 700), t.snr_db + rng.normal(5, 10));
    if (has(kCochannel) || (cfg.p_cochannel > 0 && rng.uniform() < cfg.p_cochannel)) other(sign(rng) * rng.uniform(8, 40), t.snr_db - rng.uniform(6, 20));

    Noise &nc = sc.noise;
    if (has(kImpulses)) {
        if (rng.uniform() < 0.7) {
            nc.qrn_rate_hz = log_uniform(rng, 0.1, 8);
            nc.qrn_level_db = rng.uniform(5, 35);
        }
        if (nc.qrn_rate_hz == 0 || rng.uniform() < 0.3) {
            nc.crackle_prob = log_uniform(rng, 1e-4, 1e-2);
            nc.crackle_level_db = rng.uniform(5, 25);
        }
    }
    if (has(kInterferers)) {
        static const double kp[] = {0.4, 0.25, 0.25, 0.1};   // carrier, SSB, RTTY/FT8, radar
        for (int64_t i = 0, n = 1 + rng.integers(2); i < n; i++) {
            switch (weighted(rng, kp, 4)) {
            case 0: {
                const double f = cfg.center_hz + sign(rng) * rng.uniform(40, 700);
                nc.carriers.emplace_back(f, rng.uniform(0, 35));
                break;
            }
            case 1: {
                const double f = rng.uniform(300, 1500);
                nc.ssb.emplace_back(f, rng.uniform(-5, 20));
                break;
            }
            case 2: {
                const double f = rng.uniform(300, 1400), l = rng.uniform(0, 25);
                nc.fsk.push_back({f, l, rng.uniform() < 0.5});
                break;
            }
            default: nc.radar_db = rng.uniform(0, 20);
            }
        }
    }
    if (has(kPowerline)) {
        nc.powerline_db = rng.uniform(0, 20);
        nc.line_hz = rng.uniform() < 0.5 ? 50.0 : 60.0;
    }

    sc.receiver = has(kReceiverHarsh) ? harsh_receiver(rng, cfg.center_hz, sc.fs, cfg.p_agc)
                                      : benign_receiver(rng, cfg.center_hz, cfg.p_agc);
    return sc;
}

} // namespace csim

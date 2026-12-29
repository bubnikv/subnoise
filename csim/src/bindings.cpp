// bindings.cpp — the _csim Python module (nanobind). Specs come in as plain dicts built by
// subnoise/sim_cpp.py from subnoise's SceneConfig; arrays go out as numpy arrays. Every entry point
// releases the GIL while it computes. Part of subnoise.
#include <cmath>
#include <memory>
#include <stdexcept>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "sampler.h"
#include "sim.h"
#include "stream.h"
#include "text.h"

namespace nb = nanobind;
using namespace csim;

namespace {

template <typename T>
T get(const nb::dict &d, const char *key, T dflt) {
    if (!d.contains(key)) return dflt;
    nb::handle v = d[key];
    if (v.is_none()) return dflt;
    return nb::cast<T>(v);
}

Style style_from(const nb::dict &d) {
    Style s;
    s.wpm = get(d, "wpm", s.wpm);
    s.farnsworth_wpm = get(d, "farnsworth_wpm", 0.0);
    s.farnsworth_word_prob = get(d, "farnsworth_word_prob", 1.0);
    s.keyer = get(d, "keyer", s.keyer);
    s.weight = get(d, "weight", s.weight);
    s.dit_ratio = get(d, "dit_ratio", s.dit_ratio);
    s.element_gap = get(d, "element_gap", s.element_gap);
    s.char_gap = get(d, "char_gap", s.char_gap);
    s.word_gap = get(d, "word_gap", s.word_gap);
    s.jitter = get(d, "jitter", s.jitter);
    s.speed_drift = get(d, "speed_drift", s.speed_drift);
    s.rise_ms = get(d, "rise_ms", s.rise_ms);
    s.ramp = get(d, "ramp", s.ramp);
    s.on_off_imbalance = get(d, "on_off_imbalance", s.on_off_imbalance);
    s.pause_prob = get(d, "pause_prob", 0.0);
    s.pause_min_s = get(d, "pause_min_s", 1.0);
    s.pause_max_s = get(d, "pause_max_s", 6.0);
    return s;
}

Channel channel_from(const nb::dict &d) {
    Channel c;
    if (d.contains("paths"))
        for (nb::handle h : nb::cast<nb::list>(d["paths"])) {
            nb::dict p = nb::cast<nb::dict>(h);
            Path q;
            q.delay_ms = get(p, "delay_ms", 0.0);
            q.doppler_spread_hz = get(p, "doppler_spread_hz", 0.1);
            q.doppler_shift_hz = get(p, "doppler_shift_hz", 0.0);
            q.gain_db = get(p, "gain_db", 0.0);
            q.rician_k_db = get(p, "rician_k_db", kNaN);
            c.paths.push_back(q);
        }
    c.qsb_depth_db = get(d, "qsb_depth_db", 0.0);
    c.qsb_period_s = get(d, "qsb_period_s", 20.0);
    c.antenna_correlation = get(d, "antenna_correlation", 0.3);
    return c;
}

Receiver receiver_from(const nb::dict &d) {
    Receiver r;
    r.filter_low_hz = get(d, "filter_low_hz", r.filter_low_hz);
    r.filter_high_hz = get(d, "filter_high_hz", r.filter_high_hz);
    r.filter_edge_hz = get(d, "filter_edge_hz", r.filter_edge_hz);
    r.agc = get(d, "agc", r.agc);
    r.agc_attack_ms = get(d, "agc_attack_ms", r.agc_attack_ms);
    r.agc_decay_ms = get(d, "agc_decay_ms", r.agc_decay_ms);
    r.agc_hang_ms = get(d, "agc_hang_ms", r.agc_hang_ms);
    r.agc_target = get(d, "agc_target", r.agc_target);
    r.agc_max_gain_db = get(d, "agc_max_gain_db", r.agc_max_gain_db);
    r.clip_level = get(d, "clip_level", kNaN);
    r.adc_bits = get(d, "adc_bits", 0);
    r.blanker_threshold = get(d, "blanker_threshold", kNaN);
    return r;
}

Station station_from(const nb::dict &t) {
    Station st;
    st.text = get(t, "text", std::string());
    st.random_trim = get(t, "random_trim", false);
    st.fit = get(t, "fit", true);
    st.lead_s = get(t, "lead_s", st.lead_s);
    st.pitch_hz = get(t, "pitch_hz", st.pitch_hz);
    st.snr_db = get(t, "snr_db", st.snr_db);
    st.style = style_from(nb::cast<nb::dict>(t["style"]));
    st.channel = channel_from(nb::cast<nb::dict>(t["channel"]));
    nb::dict tx = nb::cast<nb::dict>(t["tx"]);
    st.tx.chirp_hz = get(tx, "chirp_hz", 0.0);
    st.tx.chirp_tau_ms = get(tx, "chirp_tau_ms", 20.0);
    st.tx.drift_hz_s = get(tx, "drift_hz_s", 0.0);
    st.tx.hum_depth = get(tx, "hum_depth", 0.0);
    st.tx.phase_noise_hz = get(tx, "phase_noise_hz", 0.0);
    st.tx.phase_reset = get(tx, "phase_reset", false);
    if (t.contains("end_margin_s") && !t["end_margin_s"].is_none()) st.end_margin_s = nb::cast<double>(t["end_margin_s"]);
    st.tx.step_hz = get(tx, "step_hz", 0.0);
    st.tx.step_t = get(tx, "step_t", 0.0);
    return st;
}

Noise noise_from(const nb::dict &d) {
    Noise nc;
    nc.qrn_rate_hz = get(d, "qrn_rate_hz", 0.0);
    nc.qrn_level_db = get(d, "qrn_level_db", 20.0);
    nc.crackle_prob = get(d, "crackle_prob", 0.0);
    nc.crackle_level_db = get(d, "crackle_level_db", 15.0);
    nc.powerline_db = get(d, "powerline_db", kNaN);
    nc.line_hz = get(d, "line_hz", 50.0);
    nc.radar_db = get(d, "radar_db", kNaN);
    if (d.contains("carriers"))
        for (nb::handle h : nb::cast<nb::list>(d["carriers"])) {
            auto t = nb::cast<nb::tuple>(h);
            nc.carriers.emplace_back(nb::cast<double>(t[0]), nb::cast<double>(t[1]));
        }
    if (d.contains("ssb"))
        for (nb::handle h : nb::cast<nb::list>(d["ssb"])) {
            auto t = nb::cast<nb::tuple>(h);
            nc.ssb.emplace_back(nb::cast<double>(t[0]), nb::cast<double>(t[1]));
        }
    if (d.contains("fsk"))
        for (nb::handle h : nb::cast<nb::list>(d["fsk"])) {
            auto t = nb::cast<nb::tuple>(h);
            nc.fsk.push_back({nb::cast<double>(t[0]), nb::cast<double>(t[1]), nb::cast<std::string>(t[2]) == "ft8"});
        }
    return nc;
}

Scene scene_from(const nb::dict &d) {
    Scene sc;
    sc.duration_s = get(d, "duration_s", sc.duration_s);
    sc.fs = get(d, "fs", sc.fs);
    sc.n_ant = get(d, "n_ant", sc.n_ant);
    sc.has_target = d.contains("target") && !d["target"].is_none();
    sc.trunc_rule = d.contains("trunc_rule") && nb::cast<bool>(d["trunc_rule"]);
    sc.join_targets = d.contains("join_targets") && nb::cast<bool>(d["join_targets"]);
    if (sc.has_target) sc.target = station_from(nb::cast<nb::dict>(d["target"]));
    if (d.contains("qrm"))
        for (nb::handle h : nb::cast<nb::list>(d["qrm"])) sc.qrm.push_back(station_from(nb::cast<nb::dict>(h)));
    if (d.contains("noise")) sc.noise = noise_from(nb::cast<nb::dict>(d["noise"]));
    sc.receiver = receiver_from(nb::cast<nb::dict>(d["receiver"]));
    return sc;
}

template <typename T>
nb::ndarray<nb::numpy, T> to_numpy(std::vector<T> &&v, std::initializer_list<size_t> shape) {
    auto *heap = new std::vector<T>(std::move(v));
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    return nb::ndarray<nb::numpy, T>(heap->data(), shape, owner);
}

using F32 = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32x2 = nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

} // namespace

NB_MODULE(_csim, m) {
    m.doc() = "subnoise's HF CW simulator in C++ (see csim/src/sim.h)";

    m.def("render", [](nb::dict spec, uint64_t seed, bool keep_audio, int feat_norm, nb::object bed, int feat_short) {
        Scene sc = scene_from(spec);
        F32 bed_arr;
        if (!bed.is_none()) {                   // one bed for every antenna, n = duration_s * fs samples
            bed_arr = nb::cast<F32>(bed);
            if (bed_arr.shape(0) != static_cast<size_t>(std::lround(sc.duration_s * sc.fs)))
                throw std::invalid_argument("bed must have duration_s * fs samples");
            sc.bed.assign(static_cast<size_t>(sc.n_ant), bed_arr.data());
        }
        FeatureCfg f;
        f.norm = feat_norm;
        f.short_win = feat_short;
        Rendered r;
        {
            nb::gil_scoped_release rel;
            r = render_scene(sc, seed, f, keep_audio);
        }
        const size_t na = static_cast<size_t>(sc.n_ant), n = r.audio.size() / std::max<size_t>(na, 1);
        auto feats = to_numpy(std::move(r.feats), {static_cast<size_t>(r.channels), static_cast<size_t>(r.frames),
                                                   static_cast<size_t>(r.bins)});
        auto audio = to_numpy(std::move(r.audio), {keep_audio ? na : 0, keep_audio ? n : 0});
        const size_t To = static_cast<size_t>(r.out_frames);
        if (sc.join_targets) {                  // prosign symbols in the label as their letters (as the stream's targets)
            std::string l;
            for (char c : r.label) {
                if (const char *pl = prosign_letters(c)) l += pl;
                else l += c;
            }
            r.label = l;
        }
        if (sc.trunc_rule || sc.join_targets) { // + word-completeness (start, end) and run-together targets per output
            for (auto *v : {&r.trunc_s, &r.trunc_e, &r.joined})   // frame (NaN where that rule is off)
                if (v->empty()) v->assign(To, std::nanf(""));
            return nb::make_tuple(feats, r.label, audio, to_numpy(std::move(r.key), {To}), to_numpy(std::move(r.snr), {To}),
                                  to_numpy(std::move(r.trunc_s), {To}), to_numpy(std::move(r.trunc_e), {To}),
                                  to_numpy(std::move(r.joined), {To}));
        }
        return nb::make_tuple(feats, r.label, audio, to_numpy(std::move(r.key), {To}), to_numpy(std::move(r.snr), {To}));
    }, nb::arg("spec"), nb::arg("seed"), nb::arg("keep_audio") = false, nb::arg("feat_norm") = 0,
       nb::arg("bed") = nb::none(), nb::arg("feat_short") = 0,
       "spec (dict) -> (features [n_ant, frames, 3], label, audio [n_ant, n] or empty)");

    m.def("features", [](F32 audio, int norm, int repr, int short_win) {
        FeatureCfg f;
        f.norm = norm;
        f.repr = repr;
        f.short_win = short_win;
        const size_t n = audio.shape(0);
        const int frames = num_frames(n, f), nb_ = f.bin_hi - f.bin_lo;
        std::vector<float> out(static_cast<size_t>(f.channels()) * frames * nb_);
        {
            nb::gil_scoped_release rel;
            features(audio.data(), n, f, out.data());
        }
        if (f.channels() > 1)
            return to_numpy(std::move(out), {static_cast<size_t>(f.channels()), static_cast<size_t>(frames),
                                             static_cast<size_t>(nb_)});
        return to_numpy(std::move(out), {static_cast<size_t>(frames), static_cast<size_t>(nb_)});
    }, nb::arg("audio"), nb::arg("norm") = 0, nb::arg("repr") = 0, nb::arg("short_win") = 0,
       "audio [n] (3200 Hz) -> noise_q90_log1p features [frames, 3] (norm 1: running, [2, frames, 3])");

    m.def("normalize_running", [](F32x2 mag) {
        const FeatureCfg f;
        const int frames = static_cast<int>(mag.shape(0)), nb_ = static_cast<int>(mag.shape(1));
        std::vector<float> m(mag.data(), mag.data() + static_cast<size_t>(frames) * nb_);
        std::vector<float> out(2 * m.size());
        {
            nb::gil_scoped_release rel;
            normalize_running(m.data(), frames, nb_, f, out.data());
        }
        return to_numpy(std::move(out), {2, static_cast<size_t>(frames), static_cast<size_t>(nb_)});
    }, "magnitudes [frames, bins] (contiguous) -> running-normalised [2, frames, bins] (FeatureCfg norm 1)");

    m.def("receive", [](F32 audio, nb::dict rx, double fs) {
        std::vector<float> x(audio.data(), audio.data() + audio.shape(0));
        const Receiver r = receiver_from(rx);
        {
            nb::gil_scoped_release rel;
            receive(x, fs, r);
        }
        return to_numpy(std::move(x), {audio.shape(0)});
    });

    m.def("key_text", [](const std::string &text, nb::dict style, int fs, uint64_t seed, double lead_s, double total_s) {
        const Style s = style_from(style);
        Rng rng(seed);
        Keying k = key_text(text, s, fs, rng, lead_s, total_s);
        const size_t n = k.envelope.size();
        std::vector<float> gate(k.gate.begin(), k.gate.end());
        return nb::make_tuple(to_numpy(std::move(k.envelope), {n}), to_numpy(std::move(gate), {n}));
    });

    m.def("doppler", [](size_t n, double fs, double spread_hz, uint64_t seed) {
        Rng rng(seed);
        std::vector<cf> z = gaussian_doppler_process(n, fs, spread_hz, rng);
        std::vector<float> ri(2 * n);
        for (size_t i = 0; i < n; i++) { ri[2 * i] = z[i].real(); ri[2 * i + 1] = z[i].imag(); }
        return to_numpy(std::move(ri), {n, size_t(2)});
    }, "unit-power Gaussian-Doppler process -> [n, 2] (re, im)");

    m.def("estimate_duration", [](const std::string &text, nb::dict style) {
        return estimate_duration(text, style_from(style));
    });

    m.def("noise_audio", [](nb::dict noise, size_t n, int n_ant, double fs, uint64_t seed) {
        const Noise nc = noise_from(noise);
        Rng rng(seed);
        Audio a(static_cast<size_t>(n_ant), std::vector<float>(n, 0.0f));
        {
            nb::gil_scoped_release rel;
            add_noise(a, fs, nc, rng);
        }
        std::vector<float> flat;
        for (auto &ch : a) flat.insert(flat.end(), ch.begin(), ch.end());
        return to_numpy(std::move(flat), {static_cast<size_t>(n_ant), n});
    }, "the noise sources of a NoiseConfig alone (no AWGN, no receiver) -> [n_ant, n]");

    m.def("normals", [](size_t n, uint64_t seed) {
        Rng rng(seed);
        std::vector<float> v(n);
        for (auto &x : v) x = static_cast<float>(rng.normal());
        return to_numpy(std::move(v), {n});
    }, "n standard normal draws (the ziggurat), for tests");

    m.def("sincos_fast", [](F32 x) {
        const size_t n = x.shape(0);
        std::vector<float> sc(2 * n);
        for (size_t i = 0; i < n; i++) sincos_fast(x.data()[i], sc[2 * i], sc[2 * i + 1]);
        return to_numpy(std::move(sc), {n, size_t(2)});
    }, "x -> [n, 2] (sin, cos) by the simulator's fast polynomial, for tests");

    m.def("broad_message", [](uint64_t seed, bool short_) {
        Rng rng(seed);
        return short_ ? broad_short_message(rng) : broad_message(rng);
    }, nb::arg("seed"), nb::arg("short_") = false);
    m.def("short_message", [](uint64_t seed) {
        Rng rng(seed);
        return short_message(rng);
    }, nb::arg("seed"));
    m.def("random_message", [](uint64_t seed) {
        Rng rng(seed);
        return random_message(rng);
    });

    m.attr("RENDERED_IMPAIRMENTS") = kRenderedImpairments;
    m.attr("IMPAIRMENTS") = nb::make_tuple("fading", "drift", "chirp", "tx_misc", "cut", "qrm_near", "qrm_far",
                                           "cochannel", "impulses", "interferers", "powerline", "receiver");

    // One sampled scene's parameters (for the sampler's statistics against scene.py).
    m.def("sample_scene", [](uint64_t seed, double difficulty, uint32_t allowed, double p_agc) {
        Rng rng(seed);
        SamplerCfg cfg;
        cfg.allowed = allowed;
        cfg.p_agc = p_agc;
        uint32_t kinds = 0;
        const Scene sc = random_scene(rng, difficulty, cfg, &kinds);
        nb::dict d;
        d["kinds"] = kinds;
        d["has_target"] = sc.has_target;
        d["snr_db"] = sc.target.snr_db;
        d["wpm"] = sc.target.style.wpm;
        d["keyer"] = sc.target.style.keyer;
        d["n_paths"] = sc.target.channel.paths.size();
        d["n_qrm"] = sc.qrm.size();
        d["fit"] = sc.target.fit;
        d["agc"] = sc.receiver.agc;
        d["adc_bits"] = sc.receiver.adc_bits;
        const Noise &nc = sc.noise;
        d["noisy"] = nc.qrn_rate_hz > 0 || nc.crackle_prob > 0 || !std::isnan(nc.powerline_db) || !nc.carriers.empty() ||
                     !nc.ssb.empty() || !nc.fsk.empty() || !std::isnan(nc.radar_db);
        return d;
    }, nb::arg("seed"), nb::arg("difficulty"), nb::arg("allowed") = kRenderedImpairments, nb::arg("p_agc") = 0.0);

    nb::class_<BatchStream>(m, "BatchStream")
        .def("__init__", [](BatchStream *self, uint64_t seed, int batch, int threads, int depth, double duration_s,
                            int n_ant, double snr_lo, double snr_hi, double p_empty, uint32_t allowed, double difficulty,
                            double p_agc, double p_pauses, int feat_norm, double p_short, int feat_repr,
                            double p_phase, double p_edge, double p_farnsworth, double p_broad, nb::object bed,
                            double p_bed, double p_trunc, bool trunc_rule, double p_prosign, int feat_short,
                            int curriculum_steps, double prosign_word, double p_fast, double p_cochannel) {
            SamplerCfg cfg;
            cfg.duration_s = duration_s;
            cfg.n_ant = n_ant;
            cfg.snr_lo = snr_lo;
            cfg.snr_hi = snr_hi;
            cfg.p_empty = p_empty;
            cfg.allowed = allowed;
            cfg.p_agc = p_agc;
            cfg.p_pauses = p_pauses;
            cfg.feat_norm = feat_norm;
            cfg.p_short = p_short;
            cfg.feat_repr = feat_repr;
            cfg.p_phase = p_phase;
            cfg.p_edge = p_edge;
            cfg.p_farnsworth = p_farnsworth;
            cfg.p_broad = p_broad;
            cfg.p_trunc = p_trunc;
            cfg.trunc_rule = trunc_rule;
            cfg.p_prosign = p_prosign;
            cfg.feat_short = feat_short;
            cfg.curriculum_steps = curriculum_steps;
            cfg.prosign_word = prosign_word;
            cfg.p_fast = p_fast;
            cfg.p_cochannel = p_cochannel;
            if (!bed.is_none() && p_bed > 0) {        // [n_beds, n] float32: copied, owned by the stream
                const F32x2 b = nb::cast<F32x2>(bed);
                const size_t n = static_cast<size_t>(std::lround(duration_s * 3200));
                if (b.shape(1) != n || b.shape(0) == 0)
                    throw std::invalid_argument("noise beds must be [n_beds, duration_s * 3200] float32");
                cfg.beds = std::make_shared<const std::vector<float>>(b.data(), b.data() + b.size());
                cfg.bed_len = n;
                cfg.p_bed = p_bed;
            }
            new (self) BatchStream(cfg, seed, batch, threads, depth, difficulty);
        }, nb::arg("seed"), nb::arg("batch"), nb::arg("threads"), nb::arg("depth") = 8, nb::arg("duration_s") = 12.0,
           nb::arg("n_ant") = 1, nb::arg("snr_lo") = -12.0, nb::arg("snr_hi") = 30.0, nb::arg("p_empty") = 0.04,
           nb::arg("allowed") = kRenderedImpairments, nb::arg("difficulty") = 1.0, nb::arg("p_agc") = 0.0,
           nb::arg("p_pauses") = 0.0, nb::arg("feat_norm") = 0, nb::arg("p_short") = 0.0,
           nb::arg("feat_repr") = 0, nb::arg("p_phase") = 0.0,
           nb::arg("p_edge") = 0.0, nb::arg("p_farnsworth") = 0.0, nb::arg("p_broad") = 0.0,
           nb::arg("bed") = nb::none(), nb::arg("p_bed") = 0.0, nb::arg("p_trunc") = 0.0, nb::arg("trunc_rule") = false,
           nb::arg("p_prosign") = 0.0, nb::arg("feat_short") = 0, nb::arg("curriculum_steps") = 0,
           nb::arg("prosign_word") = 0.2, nb::arg("p_fast") = 0.0, nb::arg("p_cochannel") = 0.0)
        .def("next", [](BatchStream &st) {
            Batch b;
            {
                nb::gil_scoped_release rel;
                b = st.next();
            }
            const size_t B = static_cast<size_t>(b.batch), ntg = b.targets.size();
            auto feats = to_numpy(std::move(b.feats), {B, static_cast<size_t>(b.n_ant), static_cast<size_t>(b.frames),
                                                       static_cast<size_t>(b.bins)});
            const size_t To = static_cast<size_t>(b.out_frames);
            if (!b.trunc_s.empty() || !b.joined.empty()) {   // + word-completeness (start, end) and run-together
                for (auto *v : {&b.trunc_s, &b.trunc_e, &b.joined})   // targets [B, To], NaN where that rule is off
                    if (v->empty()) v->assign(B * To, std::nanf(""));
                return nb::make_tuple(feats, to_numpy(std::move(b.targets), {ntg}), to_numpy(std::move(b.lengths), {B}),
                                      to_numpy(std::move(b.snr), {B}), to_numpy(std::move(b.key), {B, To}),
                                      to_numpy(std::move(b.snr_inst), {B, To}), to_numpy(std::move(b.trunc_s), {B, To}),
                                      to_numpy(std::move(b.trunc_e), {B, To}), to_numpy(std::move(b.joined), {B, To}));
            }
            return nb::make_tuple(feats, to_numpy(std::move(b.targets), {ntg}), to_numpy(std::move(b.lengths), {B}),
                                  to_numpy(std::move(b.snr), {B}), to_numpy(std::move(b.key), {B, To}),
                                  to_numpy(std::move(b.snr_inst), {B, To}));
        }, "-> (features [B, n_ant, frames, 3], targets (concatenated), target lengths [B], SNR500 [B], "
           "key-down share [B, out_frames], instantaneous SNR500 [B, out_frames])")
        .def_prop_rw("difficulty", &BatchStream::difficulty, &BatchStream::set_difficulty);
}

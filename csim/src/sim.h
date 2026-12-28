// sim.h — the HF CW scene simulator in C++: the same models as subnoise/sim (Python), which stays the
// reference. Each function names the Python function it follows. Part of subnoise.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <array>
#include <vector>

#include "fft.h"
#include "noise.h"
#include "rng.h"

namespace csim {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---- keying (subnoise/sim/morse.py) ------------------------------------------------------------

enum Keyer { kPaddle = 0, kBug = 1, kStraight = 2, kCootie = 3 };
enum Ramp { kCosine = 0, kBlackmanHarris = 1, kHard = 2 };

struct Style {                 // KeyerStyle
    double wpm = 20.0;
    double farnsworth_wpm = 0.0;   // 0: none
    double farnsworth_word_prob = 1.0;   // with farnsworth_wpm: share of words Farnsworth-spaced (per whole word)
    int keyer = kPaddle;
    double weight = 3.0;
    double dit_ratio = 1.0;
    double element_gap = 1.0;
    double char_gap = 3.0;
    double word_gap = 7.0;
    double jitter = 0.02;
    double speed_drift = 0.0;
    double rise_ms = 5.0;
    int ramp = kCosine;
    double on_off_imbalance = 0.0;
    // long pauses: a word gap becomes a pause of log-uniform [pause_min_s, pause_max_s] with this probability
    // (the label keeps one space); 0: none
    double pause_prob = 0.0, pause_min_s = 1.0, pause_max_s = 6.0;
    double dit_s() const { return 1.2 / wpm; }
    double mean_pause_s() const {
        return pause_max_s > pause_min_s ? (pause_max_s - pause_min_s) / std::log(pause_max_s / pause_min_s) : pause_min_s;
    }
};

struct Span { char c; int64_t a, b; };     // a character's first key-down to its last key-up, samples

struct Keying {
    std::vector<float> envelope;           // shaped, 0..1
    std::vector<uint8_t> gate;             // key down
    std::vector<Span> spans;
    std::vector<float> keydown_age;        // seconds since the last key-down edge
};

const char *morse_code(char c);            // nullptr when the character has no code
double estimate_duration(const std::string &text, const Style &s);
std::string fit_text(const std::string &text, const Style &s, double max_s, Rng *rng, int min_words = 1);
Keying key_text(const std::string &text, const Style &s, int fs, Rng &rng, double lead_s, double total_s);

// ---- channel (subnoise/sim/channel.py) -----------------------------------------------------------

struct Path {
    double delay_ms = 0.0;
    double doppler_spread_hz = 0.1;
    double doppler_shift_hz = 0.0;
    double gain_db = 0.0;
    double rician_k_db = kNaN;             // NaN: Rayleigh
};

struct Channel {                           // ChannelModel; no paths: static
    std::vector<Path> paths;
    double qsb_depth_db = 0.0;
    double qsb_period_s = 20.0;
    double antenna_correlation = 0.3;
};

std::vector<cf> gaussian_doppler_process(size_t n, double fs, double spread_hz, Rng &rng);
// x [n] -> out [n_ant][n]
// gain_pow (optional): per sample, the channel's power gain on the station (paths with their Doppler
// processes, shifts and QSB; delays ignored), averaged over the antennas
std::vector<std::vector<cf>> apply_channel(const std::vector<cf> &x, double fs, const Channel &ch, int n_ant, Rng &rng,
                                           std::vector<float> *gain_pow = nullptr);

// ---- receiver (subnoise/sim/receiver.py) ---------------------------------------------------------

struct Receiver {                          // ReceiverConfig
    double filter_low_hz = 300.0, filter_high_hz = 1500.0, filter_edge_hz = 50.0;
    bool agc = true;
    double agc_attack_ms = 2.0, agc_decay_ms = 300.0, agc_hang_ms = 0.0, agc_target = 0.3, agc_max_gain_db = 60.0;
    double clip_level = 1.0;               // NaN: none
    int adc_bits = 16;                     // 0: none
    double blanker_threshold = kNaN;       // NaN: none
};

void receive(std::vector<float> &x, double fs, const Receiver &r);   // one antenna, in place

// ---- features (subnoise/features.py) ----------------------------------------------------------------

struct FeatureCfg {
    int fs = 3200, fft_length = 256, hop_length = 48, bin_lo = 63, bin_hi = 66;   // bins [lo, hi): 787.5-812.5 Hz
    double quantile = 0.9;
    // 0: noise_q90_log1p over the whole window (DeepCW). 1: "running" (track B, B1): the same q90 level over
    // the trailing running_s (causal; the first warm_s of a stream use its first warm_s), plus a second
    // channel log(q90 level / q20 noise floor) — the applied gain against the noise, independent of the
    // receiver's absolute gain
    int norm = 0;
    double running_s = 3.0, warm_s = 1.0, floor_q = 0.2;
    int update_frames = 8;                 // the level is recomputed every this many frames (120 ms), then held
    // 0: magnitudes only (DeepCW). Coherent input (track B, window norm only), two more channels with the phase:
    // 1 "logpolar": L cos(phi), L sin(phi) with L = log1p(|z| / noise); 2 "linear": Re z / noise, Im z / noise
    int repr = 0;
    // > 0 (norm 1, repr 0): multi-resolution input, a short Hann window of this many samples centred in the frame
    // (zero-padded to fft_length: the same bins and hop), running-normalised on its own -> [L, gain, L_short]
    int short_win = 0;
    int channels() const { return (norm == 1 ? 2 : 1) + (repr != 0 ? 2 : 0) + (short_win > 0 ? 1 : 0); }
};

int num_frames(size_t n_samples, const FeatureCfg &f);
// audio [n] -> [frames][bins] magnitudes
void magnitudes(const float *audio, size_t n, const FeatureCfg &f, float *out);
// audio [n] -> [frames][bins] magnitudes and the complex bins (re, im; frame-start phase reference)
void spectrum(const float *audio, size_t n, const FeatureCfg &f, float *mag, float *re, float *im);
// mag [frames][bins] -> out [2][frames][bins] (f.norm 1: normalised bins, then the gain channel)
void normalize_running(const float *mag, int frames, int nb, const FeatureCfg &f, float *out);
// audio [n] -> [channels][frames][bins]: magnitudes, then normalised by f.norm
void features(const float *audio, size_t n, const FeatureCfg &f, float *out);
// f.short_win > 0: [L, gain, L_short][frames][bins] (stream.cpp, out of line)
void features_multires(const float *audio, size_t n, const FeatureCfg &f, float *out);

// ---- scene (subnoise/sim/scene.py) -------------------------------------------------------------------

struct Tx {                                // TxImpairments
    double chirp_hz = 0.0, chirp_tau_ms = 20.0, drift_hz_s = 0.0, hum_depth = 0.0, phase_noise_hz = 0.0;
    bool phase_reset = false;              // keyed oscillator: a random carrier phase at each key-down
    double step_hz = 0.0, step_t = 0.0;    // a frequency step of step_hz from step_t (s) on (RIT, retune)
};

struct Station {
    std::string text;
    bool random_trim = false;              // fit_text may drop words from the start (a random message)
    bool fit = true;
    double lead_s = 0.5, pitch_hz = 800.0, snr_db = 20.0;
    double end_margin_s = kNaN;            // set (fit only): the text is shifted so its last mark ends this long
                                           // before the window's end (a clip cut tight at its end)
    Style style;
    Channel channel;
    Tx tx;
};

struct Scene {
    double duration_s = 12.0;
    int fs = 3200;
    int n_ant = 1;
    bool has_target = true;
    Station target;
    std::vector<Station> qrm;              // other CW stations (fit = false)
    Noise noise;                           // QRN, crackle, power line, carriers, SSB, FSK, radar
    Receiver receiver;
    // A recorded noise bed per antenna (n samples at fs, scaled to the white floor's density; real band noise
    // without a keyed line at the centre) in place of the white Gaussian floor; empty: the white floor.
    std::vector<const float *> bed;        // one per antenna (render) or per antenna drawn (stream)
    // Truncation rule (labels and the word-completeness targets; off: the labels of every earlier run). The
    // target's characters are labelled from the first one with >= 2 dits of silence after the window start (or
    // after the visible end of a cut character) to the last with >= 2 dits before the window end; the first
    // (last) labelled word is "truncated" when that silence is < 5 dits: the audio cannot show whether it began
    // (ended) there. Fitted texts then end >= 5.5 dits before the window end. Dits of the target's speed.
    bool trunc_rule = false;
    // Run-together targets: per output frame whether the second letter of a junction follows without a letter
    // gap (a prosign symbol, prosign_letters) or after one (Rendered::joined); off: nothing computed
    bool join_targets = false;
};
// prosign symbols of the text (one character each, sent run together): '+' <AR>, '=' <BT>, '*' <SK>, '(' <KN>,
// '&' <AS>, '#' <BK>, '!' <SN>, '%' <HH>; their letters for the label (nullptr for other characters)
const char *prosign_letters(char c);
const char *morse_code(char c);

double snr_to_amplitude(double snr500_db, double fs);
// the station's real audio [n_ant][n] added into out; returns its label (characters wholly inside)
// The truth behind a station's audio, per sample of the window (for auxiliary training targets).
struct StationTruth {
    std::vector<uint8_t> gate;             // key down
    std::vector<float> gain_pow;           // the channel's power gain (1 on a static channel)
    // trunc_rule: whether the first / last labelled word is truncated (-1: no labelled character), and the
    // window samples where the first word ends and the last word begins
    int trunc_start = -1, trunc_end = -1;
    int64_t first_word_end = -1, last_word_start = -1;
    // join_targets: the junctions between consecutive labelled characters of a word, window samples (gap start,
    // gap end) and 1 (run together, '^') / 0 (a letter gap)
    std::vector<std::array<int64_t, 2>> join_gap;
    std::vector<float> join_val;
};
std::string render_station(const Station &st, const Scene &sc, Rng &rng, std::vector<std::vector<float>> &out,
                           StationTruth *truth = nullptr);

struct Rendered {
    std::vector<float> audio;              // [n_ant][n]
    std::vector<float> feats;              // [channels][frames][bins], channels = n_ant x FeatureCfg::channels()
    int frames = 0, bins = 0, channels = 1;
    std::string label;
    // per output frame of the model (input frames / 2: 30 ms), the target's truth:
    int out_frames = 0;
    std::vector<float> key;                // key-down share of the frame (0 without a target)
    std::vector<float> snr;                // instantaneous SNR500, dB, ~100 ms smoothed (NaN without a target)
    // trunc_rule only (else empty): per output frame, 1 / 0 whether the first word is truncated at its start on the
    // frames up to that word's end (trunc_s), the same for the last word's end from that word's start (trunc_e);
    // NaN elsewhere and without a labelled character
    std::vector<float> trunc_s, trunc_e;
    // join_targets only (else empty): per output frame 1 / 0 on a letter junction's frames (run together or not),
    // NaN elsewhere
    std::vector<float> joined;
};

Rendered render_scene(const Scene &sc, uint64_t seed, const FeatureCfg &f, bool keep_audio);

} // namespace csim

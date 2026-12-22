// noise.h — noise and interference sources, as subnoise/sim/noise.py. Each adds real audio into
// out[n_ant][n]; levels are relative to the unit-variance AWGN. Part of subnoise.
#pragma once

#include <limits>
#include <string>
#include <vector>

#include "rng.h"

namespace csim {

struct Fsk { double center_hz, level_db; bool ft8; };

struct Noise {                             // NoiseConfig
    double qrn_rate_hz = 0.0, qrn_level_db = 20.0;
    double crackle_prob = 0.0, crackle_level_db = 15.0;
    double powerline_db = std::numeric_limits<double>::quiet_NaN(), line_hz = 50.0;   // NaN: none
    std::vector<std::pair<double, double>> carriers;   // (Hz, SNR500 dB)
    std::vector<std::pair<double, double>> ssb;        // (centre Hz, dB re the noise in 500 Hz)
    std::vector<Fsk> fsk;
    double radar_db = std::numeric_limits<double>::quiet_NaN();                       // NaN: none
};

using Audio = std::vector<std::vector<float>>;

void qrn_crashes(Audio &out, double fs, Rng &rng, double rate_hz, double level_db, double correlation = 0.9);
void crackle(Audio &out, Rng &rng, double prob, double level_db);
void powerline_noise(Audio &out, double fs, Rng &rng, double line_hz, double level_db);
std::vector<float> carrier(size_t n, double fs, double freq_hz, Rng &rng);
std::vector<float> ssb_splatter(size_t n, double fs, Rng &rng, double center_hz, double bw_hz = 2400.0);
std::vector<float> fsk(size_t n, double fs, Rng &rng, double center_hz, double shift_hz, double baud, int tones);
void radar_pulses(Audio &out, double fs, Rng &rng, double level_db);

// every source of `noise` into out, in render_scene()'s order (subnoise/sim/scene.py)
void add_noise(Audio &out, double fs, const Noise &noise, Rng &rng);

} // namespace csim

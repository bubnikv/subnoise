// sampler.h — random scene configurations, as subnoise/sim/scene.py random_scene_config(): a clean
// baseline (one station, static channel, benign receiver) plus K ~ Poisson(1.6 d) impairments drawn
// from a weighted menu without replacement. Part of subnoise.
#pragma once

#include <memory>

#include <cstdint>

#include "sim.h"

namespace csim {

// The impairment menu, in scene.py's order.
enum Impairment : uint32_t {
    kFading, kDrift, kChirp, kTxMisc, kCut, kQrmNear, kQrmFar, kCochannel, kImpulses, kInterferers, kPowerline,
    kReceiverHarsh, kNumImpairments
};

// The impairments the C++ renderer draws: all of them.
constexpr uint32_t kRenderedImpairments = (1u << kNumImpairments) - 1;

struct SamplerCfg {
    double duration_s = 12.0;
    int n_ant = 1;
    double center_hz = 800.0;
    double snr_lo = -12.0, snr_hi = 30.0;   // SNR500
    double p_empty = 0.04;
    double p_agc = 0.0;                     // scenes whose receiver has an AGC (scene.py P_AGC)
    double p_pauses = 0.0;                  // scenes whose target pauses 1-6 s at some word gaps (scene.py)
    double p_short = 0.0;                   // scenes whose target sends one short message, noise around it
    double p_broad = 0.0;                   // scenes whose target text comes from the broad generator (text_broad.cpp;
                                            // 0: no draw at all, the default scenes stay byte-identical)
    double p_edge = 0.0;                    // scenes whose target text starts (or ends) right at the window edge
    double p_farnsworth = 0.0;              // scenes whose target sends Farnsworth (whole transmission or whole words)
    double p_trunc = 0.0;                   // scenes cut across the target's transmission at a random point
                                            // (fit off, lead -5..0.6 s): truncated characters and words at both
                                            // edges; 0: no draw at all
    bool trunc_rule = false;                // Scene::trunc_rule for every scene (labels + targets)
    double p_prosign = 0.0;                 // scenes whose text gets run-together prosigns (<AR> <SK> <BT> <KN> <BK>
                                            // <AS>, rarely <SN> <HH>: '^'); > 0 also turns Scene::join_targets on
                                            // for every scene; 0: no draw at all
    double prosign_word = 0.2;              // with p_prosign: the share of words followed by a prosign
    double p_fast = 0.0;                    // scenes whose target sends fast (log-uniform 24-45 WPM; straight keys and
                                            // cooties stay <= 28): contest speeds; 0: no draw at all
    double p_cochannel = 0.0;               // scenes given a co-channel station (8-40 Hz away, 6-20 dB weaker) besides
                                            // the impairment draw: crowded bands; 0: no draw at all
    double p_phase = 0.0;                   // scenes whose target has phase impairments (keyed oscillator,
                                            // oscillator wander, a frequency step): coherent input's robustness
    int feat_norm = 0;                      // FeatureCfg::norm
    int feat_repr = 0;                      // FeatureCfg::repr
    int feat_short = 0;                     // FeatureCfg::short_win
    // > 0: batch i renders at difficulty min(1, 0.2 + 0.8 i / curriculum_steps), fixed per batch index (train.py's
    // ramp; set_difficulty is ignored): the same batches whatever the prefetch timing (teacher-output caches)
    int curriculum_steps = 0;
    uint32_t allowed = kRenderedImpairments;
    // recorded noise beds (BatchStream): p_bed of the scenes take beds [n_beds][bed_len] in place of the white
    // floor; drawn from a separate random stream, so p_bed = 0 leaves every scene byte-identical
    double p_bed = 0.0;
    std::shared_ptr<const std::vector<float>> beds;
    size_t bed_len = 0;
};

Style random_style(Rng &rng, double wpm_lo, double wpm_hi);
Channel random_channel(Rng &rng);
// difficulty in [0, 1]; *kinds (optional) receives the drawn impairments as a bit mask
Scene random_scene(Rng &rng, double difficulty, const SamplerCfg &cfg, uint32_t *kinds = nullptr);

} // namespace csim

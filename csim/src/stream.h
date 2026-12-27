// stream.h — training batches rendered on a thread pool ahead of the trainer. Worker threads claim
// batch indices, sample and render every scene of a batch (scene i of the stream from seed (seed, i)),
// and hand batches out strictly in index order, so a stream is reproducible from its seed whatever
// the thread timing. At most `depth` batches are claimed beyond the last one handed out.
// Part of subnoise.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "sampler.h"

namespace csim {

struct Batch {
    int batch = 0, n_ant = 1, frames = 0, bins = 0;
    std::vector<float> feats;          // [batch][n_ant (x 2 with the running norm)][frames][bins]
    std::vector<int64_t> targets;      // the labels' class indices, concatenated
    std::vector<int64_t> lengths;      // [batch]
    std::vector<float> snr;            // [batch] SNR500 of the target, NaN for an empty scene
    int out_frames = 0;
    std::vector<float> key;            // [batch][out_frames] key-down share per output frame
    std::vector<float> snr_inst;       // [batch][out_frames] instantaneous SNR500 (dB), NaN without a target
    std::vector<float> trunc_s, trunc_e;   // trunc_rule: [batch][out_frames] word-completeness targets (Rendered)
    std::vector<float> joined;             // join_targets: [batch][out_frames] run-together targets (Rendered)
};

// subnoise.config.CHARS: ",./0123456789?A..Z" + " "; -1 for a character without a class
int char_class(char c);

class BatchStream {
public:
    BatchStream(const SamplerCfg &cfg, uint64_t seed, int batch, int threads, int depth, double difficulty);
    ~BatchStream();
    BatchStream(const BatchStream &) = delete;
    BatchStream &operator=(const BatchStream &) = delete;

    Batch next();                       // blocks until the next batch in order is ready
    void set_difficulty(double d) { m_difficulty.store(d); }
    double difficulty() const { return m_difficulty.load(); }

private:
    void worker();
    Batch render_batch(uint64_t index, double difficulty) const;

    const SamplerCfg m_cfg;
    const uint64_t m_seed;
    const int m_batch, m_depth;
    std::atomic<double> m_difficulty;
    std::mutex m_mutex;
    std::condition_variable m_ready_cv, m_space_cv;
    std::map<uint64_t, Batch> m_ready;
    uint64_t m_next_claim = 0, m_next_out = 0;
    bool m_stop = false;
    std::vector<std::thread> m_threads;
};

} // namespace csim

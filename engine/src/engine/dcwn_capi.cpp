/*
 * dcwn_capi.cpp — a C interface to DeepcwNarrowFused for tools outside SDRIAK's engine (subnoise's
 * parity test and benchmarks load it with ctypes; engine/kernel/CMakeLists.txt builds it).
 *
 * Part of subnoise. GPL-3.0-or-later.
 */
#include <cstring>
#include <string>

#include "deepcw_narrow_fused.h"

extern "C" {

// The blob at path; null on failure, with the reason in err (errlen bytes). verify: the sha256 pins.
void *dcwn_load(const char *path, int verify, const char *isa, char *err, int errlen) {
    std::string e;
    DeepcwNarrowFused::Isa want = DeepcwNarrowFused::Isa::kAuto;
    if (isa && *isa && !DeepcwNarrowFused::isa_from_name(isa, &want)) {
        std::snprintf(err, static_cast<size_t>(errlen), "unknown isa %s", isa);
        return nullptr;
    }
    auto m = DeepcwNarrowFused::load(path, verify != 0, &e, want);
    if (!m) {
        if (err && errlen > 0) std::snprintf(err, static_cast<size_t>(errlen), "%s", e.c_str());
        return nullptr;
    }
    return m.release();
}

void dcwn_free(void *h) { delete static_cast<DeepcwNarrowFused *>(h); }

unsigned dcwn_out_frames(unsigned T) { return DeepcwNarrowFused::output_frames(T); }

// tile [T][3] (noise_q90_log1p features) -> logp [out_frames(T)][42]; isa: "" for the loaded one
// key: null, or [out_frames(T)] key-down probabilities (0 without the key-state head)
void dcwn_run(void *h, const float *tile, unsigned T, float *logp, const char *isa, float *key) {
    DeepcwNarrowFused::Isa want = DeepcwNarrowFused::Isa::kAuto;
    if (isa && *isa) DeepcwNarrowFused::isa_from_name(isa, &want);
    static_cast<DeepcwNarrowFused *>(h)->run(tile, T, logp, want, key);
}

int dcwn_has_key(void *h) { return static_cast<DeepcwNarrowFused *>(h)->has_key() ? 1 : 0; }

const char *dcwn_isa(void *h) { return static_cast<DeepcwNarrowFused *>(h)->isa(); }

// int8 matrix layers (DeepcwNarrowFused::set_int8): mode 0 float, 1 int8, 2 int8 with the input projection and the
// classifier float (q8m). Returns the int8 encoder in use ("vnni",
// "generic") or "" for float.
const char *dcwn_set_int8(void *h, int mode) {
    auto *m = static_cast<DeepcwNarrowFused *>(h);
    m->set_int8(mode);
    return m->int8_isa();
}

}

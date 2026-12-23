// fastmath.h — the simulator's hot transcendental functions, written so the compiler vectorises the
// loops that call them: sin/cos (Cephes single-precision polynomials, quadrant by selection, no
// branches) for carrier and Doppler phases, and the ziggurat tables for Gaussian draws (rng.h).
// Accuracy: sincos within ~2e-7 absolute on the reduced range; callers reduce phases to [-pi, pi] in
// double first. Part of subnoise.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace csim {

// sin and cos of x, |x| <= ~1e3 (callers pass [-pi, pi]). Cephes sinf/cosf: y = x - j pi/2 in three
// parts, polynomials on [-pi/4, pi/4], swapped and negated by the quadrant j.
inline void sincos_fast(float x, float &s, float &c) {
    const float j = std::nearbyint(x * 0.63661977236758134f);            // 2/pi
    const float y = ((x - j * 1.5703125f) - j * 4.837512969970703125e-4f) - j * 7.549789948768648e-8f;
    const float z = y * y;
    const float sp = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * y + y;
    const float cp = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z
                     - 0.5f * z + 1.0f;
    const int q = static_cast<int>(j) & 3;
    const float s0 = (q & 1) ? cp : sp;
    const float c0 = (q & 1) ? sp : cp;
    s = (q & 2) ? -s0 : s0;
    c = ((q + 1) & 2) ? -c0 : c0;
}

// x[i] = amp[i] * exp(j phase[i]) for phases in [-pi, pi] (amp may be null: 1).
inline void polar_array(const float *phase, const float *amp, float *re, float *im, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float s, c;
        sincos_fast(phase[i], s, c);
        const float a = amp ? amp[i] : 1.0f;
        re[i] = a * c;
        im[i] = a * s;
    }
}

// Reduce a phase (radians, double) to [-pi, pi].
inline double wrap_pi(double p) { return p - 2.0 * M_PI * std::nearbyint(p * (0.5 / M_PI)); }

// Ziggurat tables (Marsaglia and Tsang 2000, 128 layers), built once.
struct ZigguratTables {
    uint32_t kn[128];
    float wn[128], fn[128];
    ZigguratTables() {
        const double m1 = 2147483648.0, vn = 9.91256303526217e-3;
        double dn = 3.442619855899, tn = dn;
        const double q = vn / std::exp(-0.5 * dn * dn);
        kn[0] = static_cast<uint32_t>((dn / q) * m1);
        kn[1] = 0;
        wn[0] = static_cast<float>(q / m1);
        wn[127] = static_cast<float>(dn / m1);
        fn[0] = 1.0f;
        fn[127] = static_cast<float>(std::exp(-0.5 * dn * dn));
        for (int i = 126; i >= 1; i--) {
            dn = std::sqrt(-2.0 * std::log(vn / dn + std::exp(-0.5 * dn * dn)));
            kn[i + 1] = static_cast<uint32_t>((dn / tn) * m1);
            tn = dn;
            fn[i] = static_cast<float>(std::exp(-0.5 * dn * dn));
            wn[i] = static_cast<float>(dn / m1);
        }
    }
};

inline const ZigguratTables &ziggurat_tables() {
    static const ZigguratTables t;
    return t;
}

} // namespace csim

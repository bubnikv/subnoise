// rng.h — xoshiro256++ with uniform and normal draws, seeded through splitmix64.
// One generator per scene; deterministic for a given seed. Part of subnoise.
#pragma once

#include <cmath>
#include <cstdint>

#include "fastmath.h"

namespace csim {

class Rng {
public:
    explicit Rng(uint64_t seed) {
        for (auto &w : m_s) {
            seed += 0x9E3779B97F4A7C15ull;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            w = z ^ (z >> 31);
        }
    }
    uint64_t next() {
        const uint64_t r = rotl(m_s[0] + m_s[3], 23) + m_s[0];
        const uint64_t t = m_s[1] << 17;
        m_s[2] ^= m_s[0];
        m_s[3] ^= m_s[1];
        m_s[1] ^= m_s[2];
        m_s[0] ^= m_s[3];
        m_s[2] ^= t;
        m_s[3] = rotl(m_s[3], 45);
        return r;
    }
    // [0, 1)
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
    // 0 .. n-1
    int64_t integers(int64_t n) { return n <= 1 ? 0 : static_cast<int64_t>(uniform() * static_cast<double>(n)); }
    // standard normal: the ziggurat (Marsaglia and Tsang 2000), the layer from the low 7 bits of one
    // 64-bit draw and the value from its high 32 bits; a transcendental only in ~1 % of draws
    double normal() {
        const ZigguratTables &t = ziggurat_tables();
        for (;;) {
            const uint64_t u = next();
            const int iz = static_cast<int>(u & 127);
            const int32_t hz = static_cast<int32_t>(u >> 32);
            const uint32_t ahz = hz < 0 ? static_cast<uint32_t>(-static_cast<int64_t>(hz)) : static_cast<uint32_t>(hz);
            const float x = static_cast<float>(hz) * t.wn[iz];
            if (ahz < t.kn[iz]) return x;
            if (iz == 0) {                      // the tail beyond r
                const double r = 3.442619855899;
                double xt, y;
                do {
                    double u1 = uniform(), u2 = uniform();
                    while (u1 <= 0.0) u1 = uniform();
                    while (u2 <= 0.0) u2 = uniform();
                    xt = -std::log(u1) / r;
                    y = -std::log(u2);
                } while (y + y < xt * xt);
                return hz > 0 ? r + xt : -r - xt;
            }
            if (t.fn[iz] + uniform() * (t.fn[iz - 1] - t.fn[iz]) < std::exp(-0.5 * static_cast<double>(x) * x))
                return x;
        }
    }
    double normal(double mu, double sd) { return mu + sd * normal(); }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t m_s[4];
};

} // namespace csim

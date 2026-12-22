// rng.h — xoshiro256++ with uniform and normal draws, seeded through splitmix64.
// One generator per scene; deterministic for a given seed. Part of subnoise.
#pragma once

#include <cmath>
#include <cstdint>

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
    // standard normal (Box-Muller, the second value cached)
    double normal() {
        if (m_have) {
            m_have = false;
            return m_spare;
        }
        double u1 = uniform();
        while (u1 <= 0.0) u1 = uniform();
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        m_spare = r * std::sin(2.0 * M_PI * u2);
        m_have = true;
        return r * std::cos(2.0 * M_PI * u2);
    }
    double normal(double mu, double sd) { return mu + sd * normal(); }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t m_s[4];
    double m_spare = 0.0;
    bool m_have = false;
};

} // namespace csim

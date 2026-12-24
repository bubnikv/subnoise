// text.cpp — see text.h. The word lists and probabilities are text.py's. Part of subnoise.
#include "text.h"

#include <array>
#include <cstdio>
#include <sstream>
#include <vector>

namespace csim {
namespace {

const char *kLetters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const char *kDigits = "0123456789";
const std::string kAlnum = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
const std::string kAll = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,./?";

std::vector<std::string> split(const char *s) {
    std::vector<std::string> v;
    std::istringstream is(s);
    for (std::string t; is >> t;) v.push_back(t);
    return v;
}

const std::vector<std::string> &prefixes() {
    static const auto v = split(
        "K W N AA AB AC AD AE AF AG AI AJ AK KA KB KC KD KE KF KG KI KJ KK KN KO WA WB WD "
        "VE VA VK ZL JA JH JR JE G M 2E GM GW EI F DL DK DJ DO DA ON PA OZ SM LA OH ES YL LY SP OK OM HA "
        "YO LZ SV 9A S5 OE HB9 I IK IZ EA EB EC CT CU EA8 UA RA RU RV R UR UT US EU EW 4X 5B "
        "ZS PY PU LU CE CX HK YV XE CO KP4 KH6 KL7 VU BY BG BA HL DS VR2 9V YB DU A6 A7 HZ");
    return v;
}

const std::vector<std::string> &words() {
    static const auto v = split(
        "CQ DE K KN SK BK AR TU 73 88 GM GA GE GN UR RST 599 5NN 579 559 449 339 NAME QTH RIG ANT PWR WX "
        "HR ES FB OM YL XYL QSL QRZ QRL QRM QRN QSB QSY QRS QRQ QRT QRV QRX QSO QTH TNX TKS PSE AGN HW CPY "
        "SOLID RPT FER THE AND IS IN TO OF WITH ON AT VERY GOOD NICE SIGNAL TODAY CONDX BAND WIND RAIN "
        "SUNNY CLOUDY COLD WARM HOT DIPOLE YAGI VERTICAL LOOP BEAM WATTS TEST CONTEST POTA SOTA IOTA WWFF "
        "MY YOUR NAME HERE THERE ALSO HOPE CU AGN SOON BEST REGARDS DX UP DOWN LISTENING QRP KEY BUG "
        "PADDLE STRAIGHT YEARS AGE OLD NEW FIRST TIME WORKED STATION ANTENNA TOWER FEET METERS MILES KM "
        "NR TOWN CITY NEAR NORTH SOUTH EAST WEST HAPPY MERRY XMAS NEW YEAR");
    return v;
}

const std::vector<std::string> &names() {
    static const auto v = split("JOHN BOB BILL JIM TOM MIKE DAVE STEVE PAUL PETER JAN HANS KARL VOJTECH PAVEL "
                                "IVAN YURI TARO KEN ANA MARIA ED AL JOE");
    return v;
}

template <typename V>
const auto &pick(const V &v, Rng &rng) { return v[static_cast<size_t>(rng.integers(static_cast<int64_t>(v.size())))]; }

std::string rst(Rng &rng) {
    static const std::vector<std::string> v = {"599", "5NN", "579", "589", "559", "449", "339", "57N", "56N"};
    return pick(v, rng);
}

std::string num(int64_t v, int width = 0) {
    char b[32];
    std::snprintf(b, sizeof b, "%0*lld", width, static_cast<long long>(v));
    return b;
}

std::string qso_text(Rng &rng) {
    const std::string a = callsign(rng), b = callsign(rng);
    switch (rng.integers(9)) {
    case 0: return "CQ CQ CQ DE " + a + " " + a + " K";
    case 1: return b + " DE " + a + " TU UR " + rst(rng) + " " + rst(rng) + " NAME " + pick(names(), rng) + " QTH " +
                   pick(words(), rng) + " HW? " + b + " DE " + a + " KN";
    case 2: return b + " " + rst(rng) + " " + num(1 + rng.integers(1999), 3);
    case 3: return "TEST " + a + " " + a;
    case 4: return a + " " + rst(rng) + " " + num(1 + rng.integers(39));
    case 5: return "R TNX FER QSO " + pick(names(), rng) + " 73 ES GL " + b + " DE " + a + " SK";
    case 6: return rng.uniform() < 0.5 ? "CQ POTA DE " + a + " " + a + " K" : "QRZ? DE " + a;
    case 7: {
        static const std::vector<std::string> ant = {"DIPOLE", "YAGI", "VERTICAL", "LOOP"}, wx = {"SUNNY", "RAIN", "COLD", "WARM"};
        const std::string w = num(5 + rng.integers(995));
        return b + " DE " + a + " RIG HR IS " + w + " W ANT " + pick(ant, rng) + " WX " + pick(wx, rng);
    }
    default: return a + " " + b;
    }
}

std::string code_groups(Rng &rng, int n, const std::string &alpha, int size) {
    std::string s;
    for (int g = 0; g < n; g++) {
        if (g) s += ' ';
        for (int i = 0; i < size; i++) s += alpha[static_cast<size_t>(rng.integers(static_cast<int64_t>(alpha.size())))];
    }
    return s;
}

std::string plain_words(Rng &rng, int n) {
    std::string s;
    for (int i = 0; i < n; i++) {
        if (i) s += ' ';
        s += pick(words(), rng);
    }
    return s;
}

// VE3NEA's character frequencies and word lengths from CW Skimmer decodes of real traffic
std::string skimmer_text(Rng &rng, int n_words) {
    static const std::string chars = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ/.,?";
    static const std::array<double, 40> freq = {13, 14, 33, 43, 41, 8, 14, 10, 14, 11, 127, 62, 69, 84, 321, 55, 43, 68,
                                                130, 8, 117, 100, 76, 168, 126, 57, 68, 95, 159, 236, 61, 23, 95, 16,
                                                40, 12, 19, 12, 9, 16};
    static const std::array<double, 17> wl = {0.0, 0.1672, 0.2569, 0.1939, 0.1745, 0.0921, 0.025, 0.008, 0.006, 0.004,
                                              0.003, 0.003, 0.002, 0.002, 0.002, 0.001, 0.001};
    auto draw = [&](const double *p, size_t n) {
        double tot = 0;
        for (size_t i = 0; i < n; i++) tot += p[i];
        double u = rng.uniform() * tot;
        for (size_t i = 0; i < n; i++) {
            u -= p[i];
            if (u < 0) return i;
        }
        return n - 1;
    };
    std::string s;
    for (int w = 0; w < n_words; w++) {
        const size_t L = draw(wl.data(), wl.size());
        if (L == 0) continue;
        if (!s.empty()) s += ' ';
        for (size_t i = 0; i < L; i++) s += chars[draw(freq.data(), freq.size())];
    }
    return s;
}

struct ContestCtx {
    std::string me, dx, nr, r;
    bool lid;
};

ContestCtx contest_ctx(Rng &rng) {   // the draws of contest_text, in its order
    ContestCtx c;
    c.me = callsign(rng);
    c.dx = callsign(rng);
    c.nr = num(1 + rng.integers(2999), 3);
    if (rng.uniform() < 0.3) {   // cut numbers: 0 -> T, 9 -> N, or 1 -> A
        const bool tn = rng.uniform() < 0.7;
        for (char &ch : c.nr) {
            if (tn && ch == '0') ch = 'T';
            else if (tn && ch == '9') ch = 'N';
            else if (!tn && ch == '1') ch = 'A';
        }
    }
    c.r = rng.uniform() < 0.8 ? std::string("5NN") : rst(rng);
    c.lid = rng.uniform() < 0.1;
    return c;
}

std::vector<std::string> contest_msgs(const ContestCtx &c) {
    const std::string &me = c.me, &dx = c.dx, &nr = c.nr, &r = c.r;
    return {"CQ TEST " + me + " " + me, me + " TEST", "CQ " + me, dx, dx + " " + dx, dx + " " + r + " " + nr,
            "TU " + r + " " + nr, "R " + r + " " + nr, "TU " + me, "TU", c.lid ? dx.substr(0, 3) + "?" : dx + "?", "AGN",
            "NR?", "?", "QRL?", "QSY", "DE " + dx, c.lid ? r + " " + nr + " " + nr : r + " " + nr};
}

std::string contest_text(Rng &rng) {
    const auto msgs = contest_msgs(contest_ctx(rng));
    std::string s;
    for (int i = 0; i < 10; i++) {
        if (i) s += ' ';
        s += pick(msgs, rng);
    }
    return s;
}

} // namespace

std::string callsign(Rng &rng) {
    std::string p = pick(prefixes(), rng);
    if (!(p.back() >= '0' && p.back() <= '9')) p += kDigits[rng.integers(10)];
    const int64_t ns = 1 + rng.integers(3);
    std::string c = p;
    for (int64_t i = 0; i < ns; i++) c += kLetters[rng.integers(26)];
    const double r = rng.uniform();
    static const std::vector<std::string> port = {"/P", "/M", "/QRP", "/MM", "/1", "/2", "/3", "/4", "/5"};
    if (r < 0.06) c += pick(port, rng);
    else if (r < 0.09) c = pick(prefixes(), rng) + "/" + c;
    return c;
}

std::string short_message(Rng &rng) {
    static const std::vector<std::string> acks = {"TU", "R", "R R", "73", "TU 73", "EE", "QRZ?", "AGN", "5NN", "599",
                                                  "CFM", "TNX", "K", "BK", "GL", "?"};
    const auto msgs = contest_msgs(contest_ctx(rng));
    const double u = rng.uniform();
    const int n = u < 0.7 ? 1 : (u < 0.92 ? 2 : 3);
    std::string s;
    for (int i = 0; i < n; i++) {
        if (i) s += ' ';
        s += rng.uniform() < 0.3 ? pick(acks, rng) : pick(msgs, rng);
    }
    return s;
}

std::string random_message(Rng &rng) {
    const double r = rng.uniform();
    if (r < 0.25) {
        std::string s;
        for (int i = 0; i < 4; i++) s += (i ? " " : "") + qso_text(rng);
        return s;
    }
    if (r < 0.40) return contest_text(rng);
    if (r < 0.55) return skimmer_text(rng, 30);
    if (r < 0.65) return plain_words(rng, 30);
    if (r < 0.80) {
        static const std::string letters = kLetters, digits = kDigits;
        const std::string *alphas[] = {&kAll, &letters, &digits, &kAlnum};
        const std::string &alpha = *alphas[rng.integers(4)];
        return code_groups(rng, 15, alpha, static_cast<int>(1 + rng.integers(6)));
    }
    std::string s;
    for (int i = 0; i < 15; i++) {
        if (i) s += ' ';
        s += rng.uniform() < 0.6 ? callsign(rng) : num(1 + rng.integers(99998));
    }
    return s;
}

} // namespace csim

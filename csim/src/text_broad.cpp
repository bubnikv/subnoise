// text_broad.cpp — the broad text generator (SamplerCfg::p_broad; text.h): the widest range of valid, meaningful
// amateur-radio CW text without any station list or log. Call signs from ITU-style structure (prefix by region and
// rarity, numeral, 1-4 letter suffix; 1x1 and special-event calls; portable and DX-prefix forms), ragchew QSOs
// (RST, name, QTH, rig, antenna, weather, age, QSL), DX pile-ups (UP, QRZ, partial calls), many contest exchange
// types (CQ WW zones, WPX serials, ARRL DX states / power, IARU ITU zones / societies, Field Day classes, Sweepstakes,
// RDXC oblasts, CWT, SKCC, grid contests), activity references (POTA, SOTA, WWFF, IOTA), Maidenhead locators,
// plain words in English, German and Czech (no diacritics: CW has none), CW abbreviations and Q codes, numbers
// (frequencies, times, serials, cut numbers), pronounceable non-words and code groups (so that the model reads the
// signal, not a language model). Only the 42-character alphabet (A-Z 0-9 , . / ? space). Part of subnoise.
#include "text.h"

#include <cstdio>
#include <sstream>
#include <vector>

namespace csim {
namespace {

std::vector<std::string> split(const char *s) {
    std::vector<std::string> v;
    std::istringstream is(s);
    for (std::string t; is >> t;) v.push_back(t);
    return v;
}

template <typename V>
const auto &pick(const V &v, Rng &rng) { return v[static_cast<size_t>(rng.integers(static_cast<int64_t>(v.size())))]; }

std::string num(int64_t v, int width = 0) {
    char b[32];
    std::snprintf(b, sizeof b, "%0*lld", width, static_cast<long long>(v));
    return b;
}

std::string letters(Rng &rng, int n) {
    std::string s;
    for (int i = 0; i < n; i++) s += static_cast<char>('A' + rng.integers(26));
    return s;
}

char digit(Rng &rng) { return static_cast<char>('0' + rng.integers(10)); }

// Prefixes without their numeral (the numeral is drawn), in three groups by how often they are heard in Europe.
const std::vector<std::string> &px_common() {
    static const auto v = split(
        "K W N AA AB AC AD AE AF AG AI AJ AK KA KB KC KD KE KF KG KI KJ KK KN KO WA WB WD "
        "VE VA G M 2E GM GW MW MM EI F DL DK DJ DO DA DB DC DD DF DG DH ON OO PA PD PE PH OZ SM SA SK LA LB OH OG "
        "ES YL LY SP SQ SO SN OK OL OM HA HG YO YP LZ SV 9A S5 OE HB I IK IZ IW EA EB EC ED CT CS UA RA RU RV RW RX "
        "RZ RN RK R UR UT US UX UY UZ EU EW EV ER 4X 4Z YU YT E7 Z3 T9 JA JH JR JE JF JG JI JJ JK JL JM JN JO 7K 7L "
        "VK ZL ZS PY PU LU CE CX HK YV XE CO TA");
    return v;
}
const std::vector<std::string> &px_dx() {
    static const auto v = split(
        "KP KH KL VP VQ VY CY VO ZF V2 V3 V4 V8 J3 J6 J7 J8 8P 6Y HI HH HP HR TG TI YN YS C6 PJ PZ FY FM FG FS FJ "
        "OX OY TF JW JX LX HV 1A T7 C3 ZB SV9 5B 4O Z6 OD JY YK YI A4 A6 A7 A9 HZ 9K EP AP 4S VU 8Q S2 9N XV XU XW "
        "HS 9M 9V YB DU BV BY BG BA BD BH VR2 XX9 DS HL 6K JT UN UK EX EY EK EZ 4L 4J 4K CN 3V 7X SU ST 5A EL 6W TU "
        "9G 5N TZ TJ TR TN 9Q 9J 9X 5H 5Z 5X 7Q C9 A2 V5 ZS 3DA 5R 3B8 3B9 FR FH S7 D2 ZD7 ZD8 ZD9 VP8 CE9 KC4 "
        "FO FK YJ H4 P29 T2 T3 KH6 KH2 3D2 A3 5W E5 ZK ZL7 VK9 VP6 VP2E VP2M VP9");
    return v;
}
const std::vector<std::string> &px_rare() {
    static const auto v = split("3Y BS7 VK0 FT5 KH1 KH3 KH4 KH5 KH7K KH8 KH9 ZS8 VP8 P5 E3 YA T5 7O JD1 BQ9 9U 9L TT TL "
                                "D6 FW ZK3 E6 T31 T32 T33 3C 3C0 S9 J5 3X");
    return v;
}

std::string base_call(Rng &rng) {
    const double u = rng.uniform();
    const std::string &p = u < 0.78 ? pick(px_common(), rng) : (u < 0.97 ? pick(px_dx(), rng) : pick(px_rare(), rng));
    std::string c = p;
    if (!(p.back() >= '0' && p.back() <= '9')) c += digit(rng);
    const double s = rng.uniform();
    const int ns = s < 0.06 ? 1 : (s < 0.38 ? 2 : (s < 0.92 ? 3 : 4));
    return c + letters(rng, ns);
}

std::string broad_call(Rng &rng) {
    const double u = rng.uniform();
    if (u < 0.04) {                                  // 1x1 and short contest calls: K3A N2T W1AW-like
        static const auto p1 = split("K N W G M F I");
        return pick(p1, rng) + std::string(1, digit(rng)) + letters(rng, static_cast<int>(1 + rng.integers(2)));
    }
    if (u < 0.09) {                                  // special event: numbers inside, long suffixes (DA26IDPD, OL25XYZ)
        static const auto p2 = split("DA DB DQ DR OL OK OM TM TO GB GR II IO IR HB SN SO HF EM EO R UE YO ZS ON OP LZ");
        std::string c = pick(p2, rng) + num(rng.integers(100));
        return c + letters(rng, static_cast<int>(1 + rng.integers(5)));
    }
    std::string c = base_call(rng);
    const double r = rng.uniform();
    if (r < 0.07) {
        static const auto suf = split("/P /M /MM /AM /QRP /A /1 /2 /3 /4 /5 /6 /7 /8 /9 /0");
        c += pick(suf, rng);
    } else if (r < 0.11) {
        const std::string &p = rng.uniform() < 0.7 ? pick(px_common(), rng) : pick(px_dx(), rng);
        std::string q = p;
        if (rng.uniform() < 0.6 && !(p.back() >= '0' && p.back() <= '9')) q += digit(rng);
        c = q + "/" + c;
    }
    return c;
}

std::string rst(Rng &rng) {
    static const auto v = split("599 5NN 579 589 559 549 449 459 339 57N 56N 55N 4NN 599 5NN 5NN");
    return pick(v, rng);
}

std::string cut(std::string s, Rng &rng) {           // cut numbers: 0 -> T (O), 9 -> N, 1 -> A, 5 -> E
    if (rng.uniform() >= 0.35) return s;
    const bool t = rng.uniform() < 0.8, more = rng.uniform() < 0.2;
    for (char &ch : s) {
        if (ch == '0') ch = t ? 'T' : 'O';
        else if (ch == '9') ch = 'N';
        else if (more && ch == '1') ch = 'A';
        else if (more && ch == '5') ch = 'E';
    }
    return s;
}

std::string grid(Rng &rng, bool six) {
    std::string g;
    g += static_cast<char>('A' + rng.integers(18));
    g += static_cast<char>('A' + rng.integers(18));
    g += digit(rng);
    g += digit(rng);
    if (six) {
        g += static_cast<char>('A' + rng.integers(24));
        g += static_cast<char>('A' + rng.integers(24));
    }
    return g;
}

const std::vector<std::string> &names() {
    static const auto v = split(
        "JOHN BOB BILL JIM TOM MIKE DAVE STEVE PAUL PETER JAN HANS KARL VOJTECH PAVEL IVAN YURI TARO KEN ANA MARIA ED "
        "AL JOE DAN FRANK GEORGE RICH RON DON GARY LARRY JERRY KEVIN CHRIS MARK TONY NICK ANDY PETE SAM RAY HANK "
        "WOLF JUERGEN KLAUS GUNTER UWE DIETER HELMUT MANFRED PETR JIRI JOSEF MILAN LADA KAREL TOMAS MARTIN ZDENEK "
        "LUBOS FRANTISEK MAREK ANDRZEJ PIOTR TADEUSZ VLAD SERGEY ALEX OLEG DMITRY IGOR GIANNI MARCO LUCA PAOLO "
        "JOSE JUAN CARLOS PEDRO LUIS PIERRE JEAN MICHEL ALAIN LARS OLE NILS ERIK SVEN MATTI JUHA ANTTI HIRO YOSHI "
        "TAKA SATO KIM LEE CHEN WANG RAJ ALI OMAR LIZ SUE KATE MARY JUDY ANNE EVA HANA JANA");
    return v;
}
const std::vector<std::string> &towns() {
    static const auto v = split(
        "PRAGUE PRAHA BRNO OSTRAVA PLZEN LIBEREC OLOMOUC BRATISLAVA KOSICE VIENNA WIEN GRAZ BERLIN MUNICH MUENCHEN "
        "HAMBURG KOELN DRESDEN LEIPZIG WARSAW KRAKOW GDANSK BUDAPEST ROME MILANO TORINO MADRID BARCELONA LISBON "
        "PARIS LYON LONDON LEEDS YORK DUBLIN OSLO STOCKHOLM HELSINKI TALLINN RIGA VILNIUS KIEV KYIV MINSK MOSCOW "
        "BOSTON NEW YORK CHICAGO DALLAS DENVER SEATTLE ATLANTA MIAMI TORONTO OTTAWA TOKYO OSAKA SYDNEY PERTH "
        "AUCKLAND RIO SANTIAGO LIMA NEAR CITY TOWN VILLAGE COUNTRY");
    return v;
}
const std::vector<std::string> &rigs() {
    static const auto v = split("IC7300 IC7610 IC705 IC7851 IC9700 K3 K4 KX2 KX3 K2 FT991 FT891 FTDX10 FTDX101 FT710 "
                                "FT817 FT818 TS590 TS890 TS990 FLEX6600 FLEX6400 ANAN SDR HOMEBREW QCX ELECRAFT "
                                "ICOM YAESU KENWOOD TENTEC ORION HB");
    return v;
}
const std::vector<std::string> &ants() {
    static const auto v = split("DIPOLE YAGI VERTICAL LOOP BEAM INV V INVV WINDOM EFHW G5RV OCF HEXBEAM SPIDERBEAM "
                                "MAGLOOP LONGWIRE QUAD 3EL 4EL 5EL GP DELTA LOOP BEVERAGE");
    return v;
}
const std::vector<std::string> &wx() {
    static const auto v = split("SUNNY CLOUDY RAIN RAINY SNOW SNOWING FOG FOGGY WINDY COLD WARM HOT MILD CLEAR OVC "
                                "STORM WET DRY FREEZING NICE FB");
    return v;
}
const std::vector<std::string> &english() {
    static const auto v = split(
        "THE AND IS IN TO OF A FOR WITH ON AT BY FROM AS BE ARE WAS WERE HAVE HAS HAD IT THIS THAT VERY GOOD NICE "
        "SIGNAL SIGNALS TODAY TONIGHT TOMORROW CONDX BAND BANDS OPEN CLOSED NOISE NOISY QUIET LOUD WEAK STRONG FADING "
        "HERE THERE ALSO HOPE SOON BEST REGARDS MANY THANKS FOR NICE QSO CALL REPORT ANTENNA TOWER FEET METERS "
        "MILES KM POWER WATTS WORKING JUST NEW OLD FIRST TIME STATION SHACK HOME WORK RETIRED YEARS LICENSED "
        "SINCE HAM RADIO CLUB MEMBER PORTABLE MOUNTAIN PARK SUMMIT BATTERY SOLAR CYCLE SUNSPOTS PROPAGATION "
        "MORNING EVENING NIGHT WEEKEND CONTEST LOG QSL CARD BURO DIRECT LOTW EQSL CLUBLOG UPLOAD SKED AGAIN LATER "
        "PLEASE SORRY LOST YOU COPY SOLID FINE ALL OK WELL BACK TO YOU OVER");
    return v;
}
const std::vector<std::string> &german() {
    static const auto v = split("DANKE FUER DAS QSO GUTE REISE VIELE GRUESSE BIS BALD SCHOENES WOCHENENDE WETTER HIER "
                                "SONNIG REGEN KALT WARM MEIN NAME IST ICH BIN UND DER DIE DAS EIN EINE NICHT GUT SEHR "
                                "ANTENNE LEISTUNG STATION FUNKER ORTSVERBAND ALLES GUTE 55 AWDH TSCHUESS");
    return v;
}
const std::vector<std::string> &czech() {
    static const auto v = split("DIKY ZA SPOJENI DEKUJI NASHLEDANOU AHOJ DOBRY DEN VECER RANO JMENO JE QTH JE POCASI "
                                "TADY HEZKY ZIMA TEPLO PRSI SNEZI ANTENA VYKON STANICE RADIO KLUB PRIJEM SLYSIM DOBRE "
                                "SPATNE SILNY SLABY ROK LET HODNE STESTI PREJI VSE NEJLEPSI MNOHO ZDARU");
    return v;
}
const std::vector<std::string> &abbr() {
    static const auto v = split(
        "ABT AGN ANT BCNU BK BTU CFM CL CONDX CPY CQ CU CUAGN CUL DE DR DX ES FB FER GA GB GD GE GL GM GN GUD HI HPE "
        "HR HV HW K KN NR NW OB OM OP OT PSE PWR R RCVD RIG RPT RPRT RST RX SIGS SK SRI TEMP TKS TMW TNX TU TX UR "
        "VY WID WKD WL WX XCVR XYL YL YRS 73 88 55 QRA QRG QRH QRK QRL QRM QRN QRO QRP QRQ QRS QRT QRU QRV QRX QRZ "
        "QSB QSK QSL QSO QSP QSY QTH QTR QTC QRZ? QSL? QTH? HW? AGN? NR? ?");
    return v;
}

std::string words_from(const std::vector<std::string> &v, Rng &rng, int n) {
    std::string s;
    for (int i = 0; i < n; i++) s += (i ? " " : "") + pick(v, rng);
    return s;
}

std::string nonword(Rng &rng) {                      // pronounceable, not a word of any list
    static const char *C = "BCDFGHJKLMNPRSTVWZ", *V = "AEIOUY";
    std::string s;
    const int n = static_cast<int>(1 + rng.integers(3));
    for (int i = 0; i < n; i++) {
        s += C[rng.integers(18)];
        s += V[rng.integers(6)];
        if (rng.uniform() < 0.3) s += C[rng.integers(18)];
    }
    return s;
}

std::string group(Rng &rng) {
    static const std::string alpha[] = {"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                                        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,./?"};
    const std::string &a = alpha[rng.integers(4)];
    std::string s;
    const int n = static_cast<int>(1 + rng.integers(7));
    for (int i = 0; i < n; i++) s += a[static_cast<size_t>(rng.integers(static_cast<int64_t>(a.size())))];
    return s;
}

std::string ragchew(Rng &rng) {
    const std::string a = broad_call(rng), b = broad_call(rng);
    std::vector<std::string> parts;
    if (rng.uniform() < 0.5) parts.push_back(b + " DE " + a);
    static const auto greet = split("GM GA GE GN HI HELLO TNX FER CALL TNX FER RPRT FB OM DR OM");
    parts.push_back(pick(greet, rng) + (rng.uniform() < 0.5 ? " " + pick(names(), rng) : ""));
    const int n = static_cast<int>(2 + rng.integers(4));
    for (int i = 0; i < n; i++) {
        const std::string r = rst(rng);
        switch (rng.integers(10)) {
        case 0: parts.push_back("UR RST " + r + " " + r); break;
        case 1: { const std::string nm = pick(names(), rng); parts.push_back("NAME HR " + nm + " " + nm); break; }
        case 2: { const std::string t = pick(towns(), rng); parts.push_back("QTH " + t + " " + t); break; }
        case 3: parts.push_back("RIG " + pick(rigs(), rng) + " PWR " + num(5 * (1 + rng.integers(200))) + " W"); break;
        case 4: parts.push_back("ANT " + pick(ants(), rng) + (rng.uniform() < 0.5 ? " UP " + num(5 + rng.integers(40)) + " M" : "")); break;
        case 5: parts.push_back("WX " + pick(wx(), rng) + " TEMP " + num(rng.integers(36)) + " C"); break;
        case 6: parts.push_back("AGE " + num(14 + rng.integers(80)) + " LIC " + num(1950 + rng.integers(76))); break;
        case 7: { static const auto q = split("BURO LOTW DIRECT EQSL CLUBLOG");
                  parts.push_back((rng.uniform() < 0.3 ? "PSE QSL VIA " : "QSL VIA ") + pick(q, rng)); break; }
        case 8: parts.push_back(words_from(english(), rng, static_cast<int>(3 + rng.integers(8)))); break;
        default: parts.push_back(words_from(abbr(), rng, static_cast<int>(2 + rng.integers(5)))); break;
        }
    }
    static const auto end = split("HW? BK KN K SK AR 73 TU 73 ES GL CUAGN 73 GB");
    parts.push_back(pick(end, rng));
    if (rng.uniform() < 0.6) parts.push_back(b + " DE " + a + (rng.uniform() < 0.5 ? " KN" : " K"));
    std::string s;
    for (auto &p : parts) s += (s.empty() ? "" : " ") + p;
    return s;
}

std::string pileup(Rng &rng) {
    const std::string dx = broad_call(rng);
    std::string s;
    const int n = static_cast<int>(4 + rng.integers(8));
    for (int i = 0; i < n; i++) {
        const std::string c = broad_call(rng);
        std::string p;
        switch (rng.integers(9)) {
        case 0: p = dx + " UP"; break;
        case 1: p = "UP " + num(1 + rng.integers(10)) + (rng.uniform() < 0.3 ? " " + num(5 + rng.integers(10)) : ""); break;
        case 2: p = c + " 5NN"; break;
        case 3: p = c + " " + rst(rng) + " TU"; break;
        case 4: p = "TU " + dx + " UP"; break;
        case 5: p = c.substr(0, static_cast<size_t>(2 + rng.integers(2))) + "?"; break;
        case 6: { static const auto q = split("QRZ? QRZ AGN? AGN QRX ? NIL CL"); p = pick(q, rng); break; }
        case 7: p = c + " " + c; break;
        default: p = "CQ " + dx + " " + dx + " UP"; break;
        }
        s += (s.empty() ? "" : " ") + p;
    }
    return s;
}

std::string exchange(Rng &rng) {                    // one contest's exchange (what follows the RST)
    static const auto states = split("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE "
                                     "NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY ON QC BC AB MB "
                                     "SK NS NB NL PE");
    static const auto obl = split("MO SP LO KL KR NV VO VL TA BA PE SV CB NS OM TO KK IR AD KA MA");
    static const auto soc = split("DARC RSGB REF ARI URE OEVSV USKA CRC SRAL SSA NRRL EDR PZK MRASZ ARRL HQ");
    static const auto fd = split("EPA WPA NFL SFL STX NTX ENY NNY WNY SDG LAX SV EB SCV ORG SB ONE ONN ONS GTA QC BC");
    switch (rng.integers(10)) {
    case 0: return cut(num(1 + rng.integers(40)), rng);                    // CQ WW zone
    case 1: return cut(num(1 + rng.integers(rng.uniform() < 0.7 ? 999 : 4999), rng.uniform() < 0.6 ? 3 : 0), rng);  // serial
    case 2: return rng.uniform() < 0.5 ? pick(states, rng) : pick(split("KW 1K 100 500 1500 5 10 400"), rng);  // ARRL DX
    case 3: return rng.uniform() < 0.6 ? cut(num(1 + rng.integers(90)), rng) : pick(soc, rng);           // IARU
    case 4: return num(1 + rng.integers(20)) + static_cast<char>('A' + rng.integers(6)) + " " + pick(fd, rng);  // Field Day
    case 5: return num(1 + rng.integers(999)) + " " + pick(split("Q A B U M S"), rng) + " " + broad_call(rng) + " " +
                   num(rng.integers(100), 2) + " " + pick(states, rng);                                  // Sweepstakes
    case 6: return pick(obl, rng);                                                                         // RDXC
    case 7: return pick(names(), rng) + " " + num(1 + rng.integers(4000));                                 // CWT
    case 8: return pick(states, rng) + " " + pick(names(), rng) + " " + num(1 + rng.integers(30000)) +
                   (rng.uniform() < 0.3 ? std::string(1, "CTS"[rng.integers(3)]) : "");                    // SKCC
    default: return grid(rng, false);                                                                       // grid
    }
}

std::string contest(Rng &rng) {
    const std::string me = broad_call(rng), dx = broad_call(rng);
    const std::string x = exchange(rng), r = rng.uniform() < 0.8 ? std::string("5NN") : rst(rng);
    const std::vector<std::string> m = {"CQ TEST " + me + " " + me, "CQ " + me + " TEST", me, me + " TEST", "TEST " + me,
                                        dx, dx + " " + dx, dx + " " + r + " " + x, "TU " + r + " " + x, "R " + r + " " + x,
                                        r + " " + x, "TU " + me, "TU", "TU 73", dx.substr(0, 3) + "?", "AGN", "NR?",
                                        "?", "QRL?", "QSY", "EE", r + " " + x + " " + x, "DE " + dx};
    std::string s;
    const int n = static_cast<int>(6 + rng.integers(8));
    for (int i = 0; i < n; i++) s += (i ? " " : "") + pick(m, rng);
    return s;
}

std::string reference(Rng &rng) {                   // sent without the dash ("K 1234", "OKFF0123"): no '-' in CW's alphabet here
    const std::string D = rng.uniform() < 0.5 ? "" : " ";
    switch (rng.integers(5)) {
    case 0: return pick(split("K US VE OK DL G F I EA SP OM HA S5 9A JA VK ZL"), rng) + D + num(1 + rng.integers(9999), 4);   // POTA
    case 1: return pick(split("OK/JC OK/LI OK/PL OK/KR OM/ZA DL/AL HB/BE OE/TI G/LD GW/NW W7A/MN VK3/VE F/AB I/LO"), rng) +
                   D + num(1 + rng.integers(300), 3);                                                    // SOTA
    case 2: return pick(split("OKFF DLFF GFF HBFF OEFF ONFF SPFF OMFF HAFF KFF VKFF"), rng) + D + num(1 + rng.integers(4000), 4);  // WWFF
    case 3: return pick(split("EU AF AS NA SA OC AN"), rng) + D + num(1 + rng.integers(200), 3);         // IOTA
    default: return grid(rng, rng.uniform() < 0.5);
    }
}

std::string activity(Rng &rng) {
    const std::string a = broad_call(rng), ref = reference(rng);
    static const auto kind = split("POTA SOTA WWFF IOTA COTA BOTA");
    const std::vector<std::string> m = {"CQ " + pick(kind, rng) + " DE " + a + " " + a + " K", a + " " + rst(rng) + " " + ref,
                                        "REF " + ref + " " + ref, "TU " + rst(rng) + " " + ref, "QRT", "QRV " + num(14000 + rng.integers(350)),
                                        broad_call(rng) + " " + rst(rng), "TU 73 " + a + " " + pick(kind, rng)};
    std::string s;
    const int n = static_cast<int>(4 + rng.integers(6));
    for (int i = 0; i < n; i++) s += (i ? " " : "") + pick(m, rng);
    return s;
}

std::string misc_tokens(Rng &rng) {                 // calls, numbers, references, times, frequencies
    std::string s;
    for (int i = 0; i < 15; i++) {
        std::string t;
        switch (rng.integers(7)) {
        case 0: case 1: t = broad_call(rng); break;
        case 2: t = num(1 + rng.integers(99998)); break;
        case 3: t = reference(rng); break;
        case 4: t = num(rng.integers(24), 2) + num(rng.integers(60), 2) + (rng.uniform() < 0.6 ? "Z" : ""); break;
        case 5: t = rng.uniform() < 0.5 ? num(1800 + rng.integers(27000)) : num(1 + rng.integers(29)) + "." + num(rng.integers(1000), 3); break;
        default: t = cut(num(rng.integers(1000)), rng); break;
        }
        s += (i ? " " : "") + t;
    }
    return s;
}

std::string plain(Rng &rng) {
    const double u = rng.uniform();
    const auto &v = u < 0.55 ? english() : (u < 0.75 ? abbr() : (u < 0.88 ? german() : czech()));
    return words_from(v, rng, 30);
}

std::string random_tokens(Rng &rng) {
    std::string s;
    for (int i = 0; i < 18; i++) s += (i ? " " : "") + (rng.uniform() < 0.5 ? nonword(rng) : group(rng));
    return s;
}

} // namespace

std::string broad_callsign(Rng &rng) { return broad_call(rng); }

std::string broad_message(Rng &rng) {
    const double r = rng.uniform();
    if (r < 0.20) return ragchew(rng) + " " + ragchew(rng);
    if (r < 0.35) return contest(rng);
    if (r < 0.45) return pileup(rng);
    if (r < 0.55) return activity(rng);
    if (r < 0.70) return plain(rng);
    if (r < 0.80) return misc_tokens(rng);
    return random_tokens(rng);
}

std::string broad_short_message(Rng &rng) {
    const std::string c = broad_call(rng), r = rng.uniform() < 0.8 ? std::string("5NN") : rst(rng), x = exchange(rng);
    const std::vector<std::string> m = {c, c + " " + c, r + " " + x, "TU " + r + " " + x, c + " " + r + " " + x, "TU",
                                        "R R", "73", "TU 73", "EE", "QRZ?", "AGN", "UP", "UP " + num(1 + rng.integers(10)),
                                        c.substr(0, 3) + "?", "CQ " + c, "TEST " + c, "CFM", "TNX", "K", "BK", "GL", "?",
                                        reference(rng), c + " " + reference(rng), "NR?", "QRL?"};
    const double u = rng.uniform();
    const int n = u < 0.7 ? 1 : (u < 0.92 ? 2 : 3);
    std::string s;
    for (int i = 0; i < n; i++) s += (i ? " " : "") + pick(m, rng);
    return s;
}

} // namespace csim

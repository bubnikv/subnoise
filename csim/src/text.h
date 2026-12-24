// text.h — random message text, as subnoise/sim/text.py: callsigns, QSO and contest exchanges, code
// groups, plain words, text with real HF traffic statistics (VE3NEA). Part of subnoise.
#pragma once

#include <string>

#include "rng.h"

namespace csim {

std::string callsign(Rng &rng);
std::string random_message(Rng &rng);
// one short transmission: 1-3 contest exchange pieces or acknowledgements ("TU", "R R", "DL1ABC 5NN 123", ...)
std::string short_message(Rng &rng);

} // namespace csim

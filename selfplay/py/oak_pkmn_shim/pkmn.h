#pragma once
// Thin shim wrapping metamon's engine/src/include/pkmn.h with oak's 16-byte
// pkmn_gen1_calc_overrides (unused by our read-only Encode::Rby5 bridge).
#define pkmn_gen1_calc_overrides _pkmn_gen1_calc_overrides_24
#include "../../zig/engine/src/include/pkmn.h"
#undef pkmn_gen1_calc_overrides
typedef struct { uint8_t bytes[16]; } pkmn_gen1_calc_overrides;

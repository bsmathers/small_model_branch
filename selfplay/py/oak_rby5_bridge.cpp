// Header-only C++23 bridge executing pokemon-labs/oak's EXACT unmodified
// Showdown::PublicView + Showdown::Bookkeeping + Showdown::Binds +
// Showdown::request_data + Encode::Rby5::encode on libpkrl's raw pkmn battles
// and protocol logs. Zero libpkmn binary dependency; compiles in ~2s.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <encode/tokens/rby5.h>
#include <showdown/bookkeeping.h>
#include <showdown/obs.h>
#include <showdown/request-data.h>
#include <showdown/view.h>

namespace {

constexpr size_t BSIZE = 384;
constexpr size_t LSIZE = 4096;

struct GameTracker {
  Showdown::PublicView public_view{};
  Showdown::Bookkeeping bk{};
  Showdown::Binds binds{};
  PKMN::Battle prev_battle{};
  bool has_prev = false;
  std::vector<uint8_t> scratch;
};

struct Rby5Bridge {
  uint32_t n_games = 0;
  std::vector<GameTracker> games;
  explicit Rby5Bridge(uint32_t n) : n_games(n), games(n) {
    for (auto &g : games) g.scratch.reserve(LSIZE + 4);
  }
};

inline std::array<uint8_t, 6> compute_pub_slots(const PKMN::Battle &cur,
                                                const Showdown::PublicView &pv,
                                                uint8_t p) {
  std::array<uint8_t, 6> out{};
  const PKMN::Side &side = cur.sides[p];
  uint8_t n = 0;
  for (uint8_t s = 1; s <= 6; s++) {
    if (side.order[s - 1] == 0) continue;
    const PKMN::Pokemon &pk = side.get(s);
    if (pk.species == PKMN::Data::Species::None) continue;
    out[n++] = pv.number[p][side.order[s - 1]];
  }
  return out;
}

inline void step_one(GameTracker &gt, const uint8_t *battle_bytes, uint8_t res_byte,
                     const uint8_t *log_bytes, uint16_t log_len, uint8_t reset_flag,
                     uint8_t *u8_pair, int16_t *i16_pair, uint8_t *legal_pair) {
  PKMN::Battle cur{};
  std::memcpy(&cur, battle_bytes, BSIZE);
  const pkmn_result res = pkmn_result(res_byte);

  if (reset_flag || !gt.has_prev) {
    gt.public_view = Showdown::PublicView{};
    gt.binds = Showdown::Binds{};
    std::array<uint8_t, 2> teamsize{};
    for (size_t s = 0; s < 2; s++) {
      for (const PKMN::Pokemon &pk : cur.sides[s].pokemon) {
        teamsize[s] += (pk.species != PKMN::Data::Species::None);
      }
    }
    gt.bk = Showdown::Bookkeeping(teamsize);
  } else {
    gt.binds.update(gt.prev_battle, cur);
  }
  gt.prev_battle = cur;
  gt.has_prev = true;

  // Normalize metamon's newer pkmn protocol log to oak's exact obs.h wire format
  // (strip the 1 extra byte on Damage.RecoilOf[reason=5] and Activate.SubstituteBlock[reason=15]),
  // then apply PublicView + split + Bookkeeping.update identically to oak/showdown/self-play.h.
  const size_t used = std::min<size_t>(log_len, LSIZE);
  if (used > 0) {
    gt.scratch.clear();
    size_t pos = 0;
    while (pos < used) {
      const uint8_t raw_t = log_bytes[pos];
      if (raw_t == 0) break;
      const auto type = Showdown::ArgType(raw_t);
      const uint8_t *d = log_bytes + pos + 1;
      const size_t oak_n = Showdown::message_size(type, d);
      size_t src_n = oak_n;
      if (type == Showdown::ArgType::Damage && oak_n == 7 && pos + 8 <= used && d[6] == 5) {
        src_n = 8;  // metamon appends [of] ident on Damage.RecoilOf
      } else if (type == Showdown::ArgType::Activate && oak_n == 2 && pos + 3 <= used && d[1] == 15) {
        src_n = 3;  // metamon appends aux_move on Activate.SubstituteBlock
      }
      if (pos + 1 + src_n > used) break;
      gt.scratch.push_back(raw_t);
      gt.scratch.insert(gt.scratch.end(), d, d + oak_n);
      pos += 1 + src_n;
    }
    gt.scratch.push_back(0);
    const size_t pn = gt.public_view.apply(gt.scratch);
    gt.scratch.resize(pn);
    gt.scratch.push_back(0);
    std::vector<Showdown::Obs> obs = Showdown::split({gt.scratch.data(), pn});
    gt.bk.update(obs);
  }

  for (uint8_t p = 0; p < 2; p++) {
    uint8_t *u8 = u8_pair + p * Encode::Rby5::U8_FIELDS;
    int16_t *i16 = i16_pair + p * Encode::Rby5::I16_FIELDS;
    uint8_t *leg_u8 = legal_pair + p * Encode::Rby5::ACTIONS;
    if (pkmn_result_type(res) != PKMN_RESULT_NONE) {
      std::memset(u8, 0, Encode::Rby5::U8_FIELDS);
      std::memset(i16, 0, Encode::Rby5::I16_FIELDS * sizeof(int16_t));
      std::memset(leg_u8, 0, Encode::Rby5::ACTIONS);
      continue;
    }
    const pkmn_choice_kind kind = (p == 0) ? pkmn_result_p1(res) : pkmn_result_p2(res);
    const Showdown::RequestData req = Showdown::request_data(cur, p, kind, gt.binds.of(cur, p));
    const auto ps = compute_pub_slots(cur, gt.public_view, p);
    bool leg_b[Encode::Rby5::ACTIONS]{};
    Encode::Rby5::encode(gt.bk, req, ps, p, u8, i16, leg_b);
    for (size_t a = 0; a < Encode::Rby5::ACTIONS; a++) {
      leg_u8[a] = leg_b[a] ? 1 : 0;
    }
  }
}

}  // namespace

extern "C" {

pkmn_result_kind pkmn_result_type(pkmn_result result) {
  return static_cast<pkmn_result_kind>(result & 0x0Fu);
}
pkmn_choice_kind pkmn_result_p1(pkmn_result result) {
  return static_cast<pkmn_choice_kind>((result >> 4) & 0x03u);
}
pkmn_choice_kind pkmn_result_p2(pkmn_result result) {
  return static_cast<pkmn_choice_kind>((result >> 6) & 0x03u);
}

void *rby5_bridge_create(uint32_t n_games) {
  return new Rby5Bridge(n_games);
}

void rby5_bridge_destroy(void *ptr) {
  delete static_cast<Rby5Bridge *>(ptr);
}

void rby5_bridge_update(void *ptr, const uint8_t *battles, const uint8_t *results,
                        const uint8_t *logs, const uint16_t *log_lens,
                        const uint8_t *reset_flags, const uint8_t *active_flags,
                        uint8_t *u8_out, int16_t *i16_out,
                        uint8_t *legal_out, uint32_t n_threads) {
  auto *br = static_cast<Rby5Bridge *>(ptr);
  const uint32_t G = br->n_games;
  const uint32_t T = std::max<uint32_t>(1, std::min<uint32_t>(n_threads, G));
  auto run_range = [&](uint32_t lo, uint32_t hi) {
    for (uint32_t g = lo; g < hi; g++) {
      if (active_flags && !active_flags[g]) continue;
      step_one(br->games[g], battles + size_t(g) * BSIZE, results[g],
               logs + size_t(g) * LSIZE, log_lens[g], reset_flags[g],
               u8_out + size_t(2 * g) * Encode::Rby5::U8_FIELDS,
               i16_out + size_t(2 * g) * Encode::Rby5::I16_FIELDS,
               legal_out + size_t(2 * g) * Encode::Rby5::ACTIONS);
    }
  };
  if (T <= 1 || G < 32) {
    run_range(0, G);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(T - 1);
  for (uint32_t t = 1; t < T; t++) {
    uint32_t lo = uint32_t(uint64_t(G) * t / T);
    uint32_t hi = uint32_t(uint64_t(G) * (t + 1) / T);
    pool.emplace_back(run_range, lo, hi);
  }
  run_range(0, uint32_t(uint64_t(G) / T));
  for (auto &th : pool) th.join();
}

}  // extern "C"

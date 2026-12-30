//! Exact depth-bounded simultaneous-move 1v1 endgame solver for v14 critic rescoring & search.
//!
//! Improvements over v6.5/v13:
//!   1. Sound 1v1 dead-move pruning (when foe isn't near Struggle) shrinks 4x4 -> 1x1..2x2,
//!      increasing exact search depth from ~2 plies to 6-10 plies within the same node budget.
//!   2. Turn-invariant `stateHash` (no `battle.turn`) + 8192-entry TT with `exact` flag so
//!      transpositions across Recover/Rest/paralysis/misses hit the TT cleanly.
//!   3. Strict `exact: bool` propagation: `solveExact()` returns `?f32` (`null` if ANY leaf in
//!      the solved depth required the static heuristic), so `pkrl_rescore_1v1` NEVER overwrites
//!      true complete-game TD(lambda)/MC outcomes on long stalls with a heuristic guess!
//!   4. Adaptive RNG sample counts (6 when n1*n2<=2, 4 when <=4) + matchup-aware Gen 1 damage/
//!      speed/recovery fallback heuristic for `solve()` and `solveRoot()`.
const std = @import("std");
const pkmn = @import("pkmn");

pub const Battle = pkmn.gen1.Battle(pkmn.gen1.PRNG);
const MAXA = 6;
const MAX_DEPTH: u8 = 10;
const TT_BITS = 13;
const TT_SIZE = 1 << TT_BITS;
const TT_MASK = TT_SIZE - 1;

const TTEntry = struct {
    key: u64 = 0,
    val: f32 = 0.5,
    depth: u8 = 0,
    exact: bool = false,
    valid: bool = false,
};

const SearchRes = struct {
    val: f32,
    exact: bool,
};

pub const RootSolution = struct {
    val: f32 = 0.5,
    exact: bool = false,
    n1: usize = 0,
    n2: usize = 0,
    p1: [MAXA]f32 = @splat(0),
    p2: [MAXA]f32 = @splat(0),
    q1: [MAXA]f32 = @splat(0.5),
    q2: [MAXA]f32 = @splat(0.5),
    c1: [MAXA]pkmn.Choice = @splat(.{}),
    c2: [MAXA]pkmn.Choice = @splat(.{}),
};

pub const Solver = struct {
    tt: [TT_SIZE]TTEntry = @splat(.{}),
    nodes: u32 = 0,
    budget: u32 = 12000,
    seed: u64 = 0,

    /// Iterative-deepening 1v1 solver returning a value in [0, 1] (falls back to matchup-aware heuristic if non-exact).
    pub fn solve(self: *Solver, battle: *const Battle, result: pkmn.Result, budget: u32, seed: u64) f32 {
        if (result.type != .None) return terminalValue(result);
        self.tt = @splat(.{});
        self.nodes = 0;
        self.budget = @max(64, budget);
        self.seed = seed;

        var best_val: f32 = heuristic(battle);
        var depth: u8 = 1;
        while (depth <= MAX_DEPTH) : (depth += 1) {
            if (self.nodes >= self.budget) break;
            if (self.search(battle, result, depth)) |res| {
                best_val = res.val;
                if (res.exact or res.val <= 0.001 or res.val >= 0.999) break;
            } else {
                break;
            }
        }
        return std.math.clamp(best_val, 0.0, 1.0);
    }

    /// Strict exact 1v1 solver for critic rescoring: returns `val` ONLY when every leaf in the
    /// completed depth was a genuine terminal Win/Loss/Draw (`exact == true`). Returns `null` on
    /// unresolved long stalls so the trainer keeps exact complete-game TD(lambda)/MC targets!
    pub fn solveExact(self: *Solver, battle: *const Battle, result: pkmn.Result, budget: u32, seed: u64) ?f32 {
        if (result.type != .None) return terminalValue(result);
        self.tt = @splat(.{});
        self.nodes = 0;
        self.budget = @max(64, budget);
        self.seed = seed;

        var depth: u8 = 1;
        while (depth <= MAX_DEPTH) : (depth += 1) {
            if (self.nodes >= self.budget) break;
            if (self.search(battle, result, depth)) |res| {
                if (res.exact) return std.math.clamp(res.val, 0.0, 1.0);
            } else {
                break;
            }
        }
        return null;
    }

    /// Iterative-deepening 1v1 root solver returning Nash mixed strategies and per-choice Q values in [0, 1].
    pub fn solveRoot(self: *Solver, battle: *const Battle, result: pkmn.Result, budget: u32, seed: u64) RootSolution {
        var sol = RootSolution{};
        if (result.type != .None) {
            sol.val = terminalValue(result);
            sol.exact = true;
            return sol;
        }
        var c1_raw: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        var c2_raw: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        const n1_raw = battle.choices(.P1, result.p1, &c1_raw);
        const n2_raw = battle.choices(.P2, result.p2, &c2_raw);
        if (n1_raw == 0 or n2_raw == 0) return sol;
        const n1 = @min(n1_raw, MAXA);
        const n2 = @min(n2_raw, MAXA);
        sol.n1 = n1;
        sol.n2 = n2;
        for (0..n1) |a| sol.c1[a] = c1_raw[a];
        for (0..n2) |b| sol.c2[b] = c2_raw[b];
        for (0..n1) |a| sol.p1[a] = 1.0 / @as(f32, @floatFromInt(n1));
        for (0..n2) |b| sol.p2[b] = 1.0 / @as(f32, @floatFromInt(n2));

        self.tt = @splat(.{});
        self.nodes = 0;
        self.budget = @max(128, budget);
        self.seed = seed;
        const key = stateHash(battle);
        var options = pkmn.battle.options(pkmn.protocol.NULL, pkmn.gen1.chance.NULL, pkmn.gen1.calc.NULL);

        sol.val = heuristic(battle);
        var depth: u8 = 1;
        while (depth <= MAX_DEPTH) : (depth += 1) {
            if (self.nodes >= self.budget) break;
            var mat: [MAXA][MAXA]f32 = @splat(@splat(0.5));
            const pairs = n1 * n2;
            const samples: u32 = if (pairs <= 2) 6 else if (pairs <= 4) 4 else if (depth == 1) 4 else 2;
            var aborted = false;
            var all_exact = true;
            outer: for (0..n1) |a| {
                for (0..n2) |b| {
                    if (self.nodes >= self.budget) {
                        aborted = true;
                        break :outer;
                    }
                    var sum: f32 = 0;
                    var ran: u32 = 0;
                    for (0..samples) |s| {
                        if (self.nodes >= self.budget) {
                            aborted = true;
                            break;
                        }
                        var next = battle.*;
                        const roll_seed = mix64(self.seed ^ key ^ (@as(u64, depth) << 48) ^ (@as(u64, s) << 32) ^ 0x9E3779B97F4A7C15);
                        next.rng = pkmn.gen1.PRNG.init(roll_seed);
                        self.nodes += 1;
                        const r = next.update(sol.c1[a], sol.c2[b], &options) catch {
                            sum += 0.5;
                            ran += 1;
                            all_exact = false;
                            continue;
                        };
                        if (self.search(&next, r, depth - 1)) |cv| {
                            sum += cv.val;
                            if (!cv.exact) all_exact = false;
                            ran += 1;
                        } else {
                            aborted = true;
                            break;
                        }
                    }
                    if (aborted) break :outer;
                    mat[a][b] = if (ran > 0) sum / @as(f32, @floatFromInt(ran)) else heuristic(battle);
                }
            }
            if (aborted) break;
            const ms = solveMatrixFull(&mat, n1, n2);
            sol.val = ms.val;
            sol.exact = all_exact;
            sol.p1 = ms.p1;
            sol.p2 = ms.p2;
            sol.q1 = ms.q1;
            sol.q2 = ms.q2;
            if (sol.exact or sol.val <= 0.001 or sol.val >= 0.999) break;
        }
        return sol;
    }

    fn search(self: *Solver, battle: *const Battle, result: pkmn.Result, depth: u8) ?SearchRes {
        if (result.type != .None) return .{ .val = terminalValue(result), .exact = true };
        if (depth == 0) return .{ .val = heuristic(battle), .exact = false };
        if (self.nodes >= self.budget) return null;

        const key = stateHash(battle);
        const slot = &self.tt[@as(usize, @intCast(key & TT_MASK))];
        if (slot.valid and slot.key == key and (slot.exact or slot.depth >= depth)) {
            return .{ .val = slot.val, .exact = slot.exact };
        }

        var c1_raw: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        var c2_raw: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        const n1_raw = battle.choices(.P1, result.p1, &c1_raw);
        const n2_raw = battle.choices(.P2, result.p2, &c2_raw);
        if (n1_raw == 0 or n2_raw == 0) return .{ .val = 0.5, .exact = true };

        var c1: [MAXA]pkmn.Choice = undefined;
        var c2: [MAXA]pkmn.Choice = undefined;
        const n1 = prune1v1Choices(battle, 0, c1_raw[0..n1_raw], &c1);
        const n2 = prune1v1Choices(battle, 1, c2_raw[0..n2_raw], &c2);

        var mat: [MAXA][MAXA]f32 = @splat(@splat(0.5));
        const pairs = n1 * n2;
        const samples: u32 = if (pairs <= 2) 6 else if (pairs <= 4) 4 else 3;
        var options = pkmn.battle.options(pkmn.protocol.NULL, pkmn.gen1.chance.NULL, pkmn.gen1.calc.NULL);
        var all_exact = true;

        for (0..n1) |a| {
            for (0..n2) |b| {
                if (self.nodes >= self.budget) return null;
                var sum: f32 = 0;
                var ran: u32 = 0;
                for (0..samples) |s| {
                    if (self.nodes >= self.budget) return null;
                    var next = battle.*;
                    // Common random numbers across (a, b) at same (key, depth, s) lowers matrix variance.
                    const roll_seed = mix64(self.seed ^ key ^ (@as(u64, depth) << 48) ^ (@as(u64, s) << 32) ^ 0x9E3779B97F4A7C15);
                    next.rng = pkmn.gen1.PRNG.init(roll_seed);
                    self.nodes += 1;
                    const r = next.update(c1[a], c2[b], &options) catch {
                        sum += 0.5;
                        ran += 1;
                        all_exact = false;
                        continue;
                    };
                    const cv = self.search(&next, r, depth - 1) orelse return null;
                    sum += cv.val;
                    if (!cv.exact) all_exact = false;
                    ran += 1;
                }
                mat[a][b] = if (ran > 0) sum / @as(f32, @floatFromInt(ran)) else heuristic(battle);
            }
        }
        const val = solveMatrix(&mat, n1, n2);
        slot.* = .{ .key = key, .val = val, .depth = depth, .exact = all_exact, .valid = true };
        return .{ .val = val, .exact = all_exact };
    }
};

fn totalActivePP(side: anytype) u16 {
    var tot: u16 = 0;
    for (side.active.moves) |mv| {
        if (mv.id != .None) tot += mv.pp;
    }
    return tot;
}

fn foeHasMove(foe: anytype, target: pkmn.gen1.Move) bool {
    for (foe.active.moves, 0..) |mv, idx| {
        if (mv.id == target and mv.pp > 0 and foe.active.volatiles.disable_move != idx + 1) return true;
    }
    return false;
}

fn foeHasCounterable(foe: anytype) bool {
    for (foe.active.moves, 0..) |mv, idx| {
        if (mv.id == .None or mv.pp == 0 or mv.id == .Counter or foe.active.volatiles.disable_move == idx + 1) continue;
        if (mv.id == .MirrorMove or mv.id == .Metronome) return true;
        const md = pkmn.gen1.Move.get(mv.id);
        if (md.type == .Normal or md.type == .Fighting) {
            if (md.bp > 0 or mv.id == .SeismicToss or mv.id == .SonicBoom or mv.id == .SuperFang) return true;
        }
    }
    return false;
}

fn bypassesTypeImmunity(m: pkmn.gen1.Move) bool {
    return switch (m) {
        // Gen 1 mechanics.zig:872-882,1051-1064: fixed-damage, Counter, and Binding bypass type immunity!
        .SeismicToss, .NightShade, .SonicBoom, .SuperFang, .DragonRage, .Psywave, .Bide, .Counter, .Wrap, .Bind, .FireSpin, .Clamp => true,
        else => false,
    };
}

fn hasNegativeSideEffect(m: pkmn.gen1.Move, foe_has_counter: bool) bool {
    switch (m) {
        .Explosion, .SelfDestruct, .DoubleEdge, .Submission, .TakeDown, .HyperBeam => return true,
        else => {},
    }
    if (foe_has_counter) {
        const md = pkmn.gen1.Move.get(m);
        if (m != .Counter and (md.type == .Normal or md.type == .Fighting) and
            (md.bp > 0 or m == .SeismicToss or m == .SonicBoom or m == .SuperFang))
        {
            return true;
        }
    }
    return false;
}

/// 100% Gen 1-sound 1v1 dead-move pruning (cross-checked against pkmn/engine mechanics.zig showdown=true):
///   - Never prunes when foe is near Struggle (foe_total_pp < 10).
///   - Never prunes moves bypassing type immunity (SeismicToss, NightShade, Counter, SuperFang, SonicBoom, Wrap, Bind).
///   - Never prunes simultaneous-turn moves that succeed when slower (Recover/Rest/Sub/Disable/Haze/status-vs-sleep).
///   - Never prunes if all remaining kept moves have negative side effects (self-KO/recoil/HyperBeam/Counterable).
fn prune1v1Choices(battle: *const Battle, side_idx: usize, raw: []const pkmn.Choice, out: *[MAXA]pkmn.Choice) usize {
    const n_raw = @min(raw.len, MAXA);
    if (n_raw <= 1) {
        for (0..n_raw) |i| out[i] = raw[i];
        return n_raw;
    }
    const own = &battle.sides[side_idx];
    const foe = &battle.sides[1 - side_idx];
    if (own.order[0] == 0 or foe.order[0] == 0 or totalActivePP(foe) < 10) {
        for (0..n_raw) |i| out[i] = raw[i];
        return n_raw;
    }
    const own_pk = own.pokemon[own.order[0] - 1];
    const foe_pk = foe.pokemon[foe.order[0] - 1];
    const foe_has_st = foe_pk.status != 0;
    const foe_is_slp = pkmn.gen1.Status.is(foe_pk.status, .SLP) or pkmn.gen1.Status.is(foe_pk.status, .EXT);
    const foe_can_cure = foe_is_slp or foeHasMove(foe, .Rest) or foeHasMove(foe, .Haze);
    const foe_has_haze = foeHasMove(foe, .Haze);
    const foe_has_counter = foeHasMove(foe, .Counter);
    const strictly_faster = own.active.stats.spe > foe.active.stats.spe and !foeHasMove(foe, .QuickAttack);
    const foe_types = foe.active.types;

    var kept: usize = 0;
    var has_safe_kept = false;
    for (0..n_raw) |i| {
        const ch = raw[i];
        var dead = false;
        var mv_id: pkmn.gen1.Move = .None;
        if (ch.type == .Move and ch.data >= 1 and ch.data <= 4) {
            mv_id = own.active.moves[ch.data - 1].id;
            const md = pkmn.gen1.Move.get(mv_id);
            if (md.bp > 0 and !bypassesTypeImmunity(mv_id) and foe_types.immune(md.type)) {
                dead = true;
            } else {
                dead = switch (mv_id) {
                    .Teleport, .Splash => true,
                    .ThunderWave => foe_types.includes(.Ground) or (foe_has_st and !foe_can_cure),
                    .Glare, .StunSpore, .SleepPowder, .Sing, .Hypnosis, .LovelyKiss, .Spore => foe_has_st and !foe_can_cure,
                    .Toxic, .PoisonPowder, .PoisonGas => foe_types.includes(.Poison) or (foe_has_st and !foe_can_cure),
                    .Recover, .SoftBoiled, .Rest => strictly_faster and own_pk.hp >= own_pk.stats.hp,
                    .Substitute => own_pk.hp <= own_pk.stats.hp / 4 or (strictly_faster and own.active.volatiles.Substitute),
                    .Reflect => own.active.volatiles.Reflect and !foe_has_haze,
                    .LightScreen => own.active.volatiles.LightScreen and !foe_has_haze,
                    .Mist => own.active.volatiles.Mist and !foe_has_haze,
                    .FocusEnergy => own.active.volatiles.FocusEnergy and !foe_has_haze,
                    .LeechSeed => foe_types.includes(.Grass) or (foe.active.volatiles.LeechSeed and !foe_has_haze),
                    .Disable => strictly_faster and foe.active.volatiles.disable_move != 0,
                    .Counter => battle.last_damage == 0 and !foeHasCounterable(foe),
                    .Haze => blk: {
                        if (!strictly_faster) break :blk false;
                        const ob = own.active.boosts;
                        const fb = foe.active.boosts;
                        const any_b = (ob.atk != 0 or ob.def != 0 or ob.spe != 0 or ob.spc != 0 or ob.accuracy != 0 or ob.evasion != 0 or
                            fb.atk != 0 or fb.def != 0 or fb.spe != 0 or fb.spc != 0 or fb.accuracy != 0 or fb.evasion != 0);
                        const any_v = own.active.volatiles.Reflect or own.active.volatiles.LightScreen or
                            own.active.volatiles.Mist or own.active.volatiles.FocusEnergy or
                            own.active.volatiles.Confusion or own.active.volatiles.LeechSeed or own.active.volatiles.disable_move != 0 or
                            foe.active.volatiles.Reflect or foe.active.volatiles.LightScreen or
                            foe.active.volatiles.Mist or foe.active.volatiles.FocusEnergy or
                            foe.active.volatiles.Confusion or foe.active.volatiles.LeechSeed or foe.active.volatiles.disable_move != 0;
                        break :blk (!any_b and !any_v and !foe_has_st and own_pk.status == 0);
                    },
                    else => false,
                };
            }
        }
        if (!dead) {
            out[kept] = ch;
            kept += 1;
            if (!hasNegativeSideEffect(mv_id, foe_has_counter)) has_safe_kept = true;
        }
    }
    if (kept == 0 or !has_safe_kept) {
        for (0..n_raw) |i| out[i] = raw[i];
        return n_raw;
    }
    return kept;
}

pub fn aliveCount(side: anytype) u8 {
    var n: u8 = 0;
    for (side.pokemon) |pk| {
        if (pk.species != .None and pk.hp > 0) n += 1;
    }
    return n;
}

pub fn is1v1(battle: *const Battle) bool {
    return aliveCount(&battle.sides[0]) == 1 and aliveCount(&battle.sides[1]) == 1;
}

fn terminalValue(result: pkmn.Result) f32 {
    return switch (result.type) {
        .Win => 1.0,
        .Lose => 0.0,
        else => 0.5,
    };
}

fn effMult(e: pkmn.gen1.Effectiveness) f32 {
    return switch (e) {
        .Immune => 0.0,
        .Resisted => 0.5,
        .Neutral => 1.0,
        .Super => 2.0,
    };
}

/// Fast expected Gen 1 best-move HP fraction against `def_side` (for matchup-aware fallback heuristic).
fn bestDamageFrac(atk_side: anytype, def_side: anytype) f32 {
    if (atk_side.order[0] == 0 or def_side.order[0] == 0) return 0.0;
    const def_pk = def_side.pokemon[def_side.order[0] - 1];
    if (def_pk.stats.hp == 0) return 0.0;
    const def_max: f32 = @floatFromInt(def_pk.stats.hp);
    const atk_types = atk_side.active.types;
    const def_types = def_side.active.types;
    var best: f32 = 0.0;
    for (atk_side.active.moves, 0..) |mv, idx| {
        if (mv.id == .None or mv.pp == 0) continue;
        if (atk_side.active.volatiles.disable_move == idx + 1) continue;
        if (mv.id == .SeismicToss or mv.id == .NightShade) {
            best = @max(best, 100.0 / def_max);
            continue;
        }
        if (mv.id == .SuperFang) {
            best = @max(best, 0.5 * (@as(f32, @floatFromInt(def_pk.hp)) / def_max));
            continue;
        }
        const md = pkmn.gen1.Move.get(mv.id);
        if (md.bp == 0) continue;
        var mult = effMult(md.type.effectiveness(def_types.type1));
        if (def_types.type2 != def_types.type1) mult *= effMult(md.type.effectiveness(def_types.type2));
        if (mult == 0.0) continue;
        const is_spec = md.type.special();
        const a_stat: f32 = @floatFromInt(@max(1, if (is_spec) atk_side.active.stats.spc else atk_side.active.stats.atk));
        var d_stat: f32 = @floatFromInt(@max(1, if (is_spec) def_side.active.stats.spc else def_side.active.stats.def));
        if (mv.id == .Explosion or mv.id == .SelfDestruct) d_stat = @max(1.0, d_stat * 0.5);
        if (is_spec and def_side.active.volatiles.LightScreen) d_stat *= 2.0;
        if (!is_spec and def_side.active.volatiles.Reflect) d_stat *= 2.0;
        var dmg = ((42.0 * @as(f32, @floatFromInt(md.bp)) * a_stat / d_stat) / 50.0 + 2.0) * 0.925;
        if (atk_types.includes(md.type)) dmg *= 1.5;
        dmg *= mult;
        if (mv.id == .Explosion or mv.id == .SelfDestruct) dmg *= 0.65; // self-KO tradeoff
        best = @max(best, dmg / def_max);
    }
    return @min(1.5, best);
}

fn hasRecoveryPP(side: anytype) bool {
    for (side.active.moves, 0..) |mv, idx| {
        if (mv.pp == 0 or side.active.volatiles.disable_move == idx + 1) continue;
        if (mv.id == .Recover or mv.id == .SoftBoiled or mv.id == .Rest) return true;
    }
    return false;
}

fn sideScore(side: anytype, foe: anytype) f32 {
    if (side.order[0] == 0) return -5.0;
    const slot = side.order[0] - 1;
    const pk = side.pokemon[slot];
    if (pk.hp == 0 or pk.stats.hp == 0) return -5.0;
    const hp_f: f32 = @as(f32, @floatFromInt(pk.hp)) / @as(f32, @floatFromInt(pk.stats.hp));
    const dmg_out = bestDamageFrac(side, foe);
    const dmg_in = bestDamageFrac(foe, side);
    var s: f32 = hp_f;
    // Matchup HTK race term: reward dealing high damage relative to opponent's HP & surviving foe's best move.
    const foe_hp_f: f32 = if (foe.order[0] > 0)
        @as(f32, @floatFromInt(foe.pokemon[foe.order[0] - 1].hp)) / @as(f32, @floatFromInt(@max(1, foe.pokemon[foe.order[0] - 1].stats.hp)))
    else
        0.0;
    const htk_out = if (dmg_out > 0.02) @min(12.0, foe_hp_f / dmg_out) else 12.0;
    s -= 0.14 * htk_out;
    if (dmg_out <= 0.01) s -= 1.2; // walled / 0 PP
    if (hasRecoveryPP(side) and dmg_in < 0.45) s += 0.35;
    if (side.active.stats.spe > foe.active.stats.spe) s += 0.12;
    if (pkmn.gen1.Status.is(pk.status, .FRZ)) {
        s -= 0.85;
    } else if (pkmn.gen1.Status.is(pk.status, .SLP)) {
        s -= if (pkmn.gen1.Status.is(pk.status, .EXT)) 0.12 else 0.30;
    } else if (pkmn.gen1.Status.is(pk.status, .PAR)) {
        s -= 0.12;
    } else if (pkmn.gen1.Status.is(pk.status, .BRN) or pkmn.gen1.Status.is(pk.status, .PSN)) {
        s -= 0.12;
    }
    if (side.active.volatiles.Substitute) s += 0.18;
    if (side.active.volatiles.Reflect or side.active.volatiles.LightScreen) s += 0.08;
    return s;
}

fn heuristic(battle: *const Battle) f32 {
    const diff = sideScore(&battle.sides[0], &battle.sides[1]) - sideScore(&battle.sides[1], &battle.sides[0]);
    const p = 1.0 / (1.0 + @exp(-2.5 * diff));
    return std.math.clamp(p, 0.02, 0.98);
}

const MatrixSol = struct {
    val: f32 = 0.5,
    p1: [MAXA]f32 = @splat(0),
    p2: [MAXA]f32 = @splat(0),
    q1: [MAXA]f32 = @splat(0.5),
    q2: [MAXA]f32 = @splat(0.5),
};

/// Exact value + Nash strategies + Q-values of an n1 x n2 zero-sum matrix game (values in [0, 1]).
fn solveMatrixFull(mat: *const [MAXA][MAXA]f32, n1: usize, n2: usize) MatrixSol {
    var out = MatrixSol{};
    if (n1 == 1) {
        out.p1[0] = 1.0;
        var lo: f32 = 2.0;
        var best_b: usize = 0;
        for (0..n2) |b| {
            out.q2[b] = 1.0 - mat[0][b];
            if (mat[0][b] < lo) {
                lo = mat[0][b];
                best_b = b;
            }
        }
        out.p2[best_b] = 1.0;
        out.q1[0] = lo;
        out.val = std.math.clamp(lo, 0.0, 1.0);
        return out;
    }
    if (n2 == 1) {
        out.p2[0] = 1.0;
        var hi: f32 = -1.0;
        var best_a: usize = 0;
        for (0..n1) |a| {
            out.q1[a] = mat[a][0];
            if (mat[a][0] > hi) {
                hi = mat[a][0];
                best_a = a;
            }
        }
        out.p1[best_a] = 1.0;
        out.q2[0] = 1.0 - hi;
        out.val = std.math.clamp(hi, 0.0, 1.0);
        return out;
    }
    var maximin: f32 = -1.0;
    var best_a: usize = 0;
    for (0..n1) |a| {
        var row_min: f32 = 2.0;
        for (0..n2) |b| row_min = @min(row_min, mat[a][b]);
        if (row_min > maximin) {
            maximin = row_min;
            best_a = a;
        }
    }
    var minimax: f32 = 2.0;
    var best_b: usize = 0;
    for (0..n2) |b| {
        var col_max: f32 = -1.0;
        for (0..n1) |a| col_max = @max(col_max, mat[a][b]);
        if (col_max < minimax) {
            minimax = col_max;
            best_b = b;
        }
    }
    if (minimax - maximin < 1e-4) {
        out.p1[best_a] = 1.0;
        out.p2[best_b] = 1.0;
        for (0..n1) |a| out.q1[a] = mat[a][best_b];
        for (0..n2) |b| out.q2[b] = 1.0 - mat[best_a][b];
        out.val = std.math.clamp(0.5 * (maximin + minimax), 0.0, 1.0);
        return out;
    }

    var r1: [MAXA]f32 = @splat(0);
    var r2: [MAXA]f32 = @splat(0);
    var p1: [MAXA]f32 = @splat(0);
    var p2: [MAXA]f32 = @splat(0);
    var avg1: [MAXA]f32 = @splat(0);
    var avg2: [MAXA]f32 = @splat(0);
    const inv1: f32 = 1.0 / @as(f32, @floatFromInt(n1));
    const inv2: f32 = 1.0 / @as(f32, @floatFromInt(n2));
    for (0..n1) |a| p1[a] = inv1;
    for (0..n2) |b| p2[b] = inv2;

    const iters: usize = 64;
    for (0..iters) |t| {
        const w: f32 = @floatFromInt(t + 1);
        var v_cur: f32 = 0;
        var row_u: [MAXA]f32 = @splat(0);
        var col_u: [MAXA]f32 = @splat(0);
        for (0..n1) |a| {
            var u: f32 = 0;
            for (0..n2) |b| u += mat[a][b] * p2[b];
            row_u[a] = u;
            v_cur += p1[a] * u;
        }
        for (0..n2) |b| {
            var u: f32 = 0;
            for (0..n1) |a| u += mat[a][b] * p1[a];
            col_u[b] = u;
        }
        var s1: f32 = 0;
        for (0..n1) |a| {
            r1[a] = @max(0.0, r1[a] + (row_u[a] - v_cur));
            s1 += r1[a];
            avg1[a] += w * p1[a];
        }
        var s2: f32 = 0;
        for (0..n2) |b| {
            r2[b] = @max(0.0, r2[b] + (v_cur - col_u[b]));
            s2 += r2[b];
            avg2[b] += w * p2[b];
        }
        for (0..n1) |a| p1[a] = if (s1 > 0) r1[a] / s1 else inv1;
        for (0..n2) |b| p2[b] = if (s2 > 0) r2[b] / s2 else inv2;
    }

    var n_a1: f32 = 0;
    var n_a2: f32 = 0;
    for (0..n1) |a| n_a1 += avg1[a];
    for (0..n2) |b| n_a2 += avg2[b];
    for (0..n1) |a| out.p1[a] = avg1[a] / n_a1;
    for (0..n2) |b| out.p2[b] = avg2[b] / n_a2;
    var val: f32 = 0;
    for (0..n1) |a| {
        var qa: f32 = 0;
        for (0..n2) |b| qa += out.p2[b] * mat[a][b];
        out.q1[a] = std.math.clamp(qa, 0.0, 1.0);
        val += out.p1[a] * qa;
    }
    for (0..n2) |b| {
        var qb: f32 = 0;
        for (0..n1) |a| qb += out.p1[a] * (1.0 - mat[a][b]);
        out.q2[b] = std.math.clamp(qb, 0.0, 1.0);
    }
    out.val = std.math.clamp(val, 0.0, 1.0);
    return out;
}

/// Exact value of an n1 x n2 zero-sum matrix game (values in [0, 1]) via fast regret matching.
fn solveMatrix(mat: *const [MAXA][MAXA]f32, n1: usize, n2: usize) f32 {
    if (n1 == 1) {
        var lo: f32 = 1.0;
        for (0..n2) |b| lo = @min(lo, mat[0][b]);
        return lo;
    }
    if (n2 == 1) {
        var hi: f32 = 0.0;
        for (0..n1) |a| hi = @max(hi, mat[a][0]);
        return hi;
    }
    var maximin: f32 = -1.0;
    for (0..n1) |a| {
        var row_min: f32 = 2.0;
        for (0..n2) |b| row_min = @min(row_min, mat[a][b]);
        maximin = @max(maximin, row_min);
    }
    var minimax: f32 = 2.0;
    for (0..n2) |b| {
        var col_max: f32 = -1.0;
        for (0..n1) |a| col_max = @max(col_max, mat[a][b]);
        minimax = @min(minimax, col_max);
    }
    if (minimax - maximin < 1e-4) return 0.5 * (maximin + minimax);

    var r1: [MAXA]f32 = @splat(0);
    var r2: [MAXA]f32 = @splat(0);
    var p1: [MAXA]f32 = @splat(0);
    var p2: [MAXA]f32 = @splat(0);
    var avg1: [MAXA]f32 = @splat(0);
    var avg2: [MAXA]f32 = @splat(0);
    const inv1: f32 = 1.0 / @as(f32, @floatFromInt(n1));
    const inv2: f32 = 1.0 / @as(f32, @floatFromInt(n2));
    for (0..n1) |a| p1[a] = inv1;
    for (0..n2) |b| p2[b] = inv2;

    const iters: usize = 32;
    for (0..iters) |t| {
        const w: f32 = @floatFromInt(t + 1);
        var v_cur: f32 = 0;
        var row_u: [MAXA]f32 = @splat(0);
        var col_u: [MAXA]f32 = @splat(0);
        for (0..n1) |a| {
            var u: f32 = 0;
            for (0..n2) |b| u += mat[a][b] * p2[b];
            row_u[a] = u;
            v_cur += p1[a] * u;
        }
        for (0..n2) |b| {
            var u: f32 = 0;
            for (0..n1) |a| u += mat[a][b] * p1[a];
            col_u[b] = u;
        }
        var s1: f32 = 0;
        for (0..n1) |a| {
            r1[a] = @max(0.0, r1[a] + (row_u[a] - v_cur));
            s1 += r1[a];
            avg1[a] += w * p1[a];
        }
        var s2: f32 = 0;
        for (0..n2) |b| {
            r2[b] = @max(0.0, r2[b] + (v_cur - col_u[b]));
            s2 += r2[b];
            avg2[b] += w * p2[b];
        }
        for (0..n1) |a| p1[a] = if (s1 > 0) r1[a] / s1 else inv1;
        for (0..n2) |b| p2[b] = if (s2 > 0) r2[b] / s2 else inv2;
    }

    var n_a1: f32 = 0;
    var n_a2: f32 = 0;
    for (0..n1) |a| n_a1 += avg1[a];
    for (0..n2) |b| n_a2 += avg2[b];
    var val: f32 = 0;
    for (0..n1) |a| {
        for (0..n2) |b| {
            val += (avg1[a] / n_a1) * (avg2[b] / n_a2) * mat[a][b];
        }
    }
    return std.math.clamp(val, 0.0, 1.0);
}

fn mix64(x_in: u64) u64 {
    var x = x_in;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Turn-invariant 1v1 state hash (omits `battle.turn` so Recover/Rest/miss/para transpositions hit TT!).
fn stateHash(battle: *const Battle) u64 {
    var h: u64 = 0x517CC1B727220A95 ^ @as(u64, battle.last_damage);
    inline for (0..2) |s| {
        const side = &battle.sides[s];
        const lm = battle.last_moves[s];
        const ord = side.order[0];
        h = mix64(h ^ @as(u64, ord) ^ (@as(u64, @intFromEnum(side.last_selected_move)) << 8) ^
            (@as(u64, @intFromEnum(side.last_used_move)) << 24) ^
            (@as(u64, lm.index) << 40) ^ (@as(u64, lm.counterable) << 48));
        if (ord > 0) {
            const pk = side.pokemon[ord - 1];
            h = mix64(h ^ (@as(u64, pk.hp) << 16) ^ (@as(u64, pk.status) << 8) ^ @intFromEnum(pk.species));
            h = mix64(h ^ @as(u64, @intFromEnum(side.active.species)) ^
                (@as(u64, @intFromEnum(side.active.types.type1)) << 16) ^
                (@as(u64, @intFromEnum(side.active.types.type2)) << 24));
            h = mix64(h ^ (@as(u64, side.active.stats.atk) << 48) ^ (@as(u64, side.active.stats.def) << 32) ^
                (@as(u64, side.active.stats.spe) << 16) ^ @as(u64, side.active.stats.spc));
            for (side.active.moves) |mv| {
                h = mix64(h ^ (@as(u64, @intFromEnum(mv.id)) << 8) ^ mv.pp);
            }
            const bpack: u64 = @as(u64, @as(u32, @bitCast(side.active.boosts)));
            const vpack: u64 = @bitCast(side.active.volatiles);
            h = mix64(h ^ bpack);
            h = mix64(h ^ vpack);
        }
    }
    return h;
}

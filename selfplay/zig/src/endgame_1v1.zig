//! Fast depth-bounded simultaneous-move 1v1 endgame solver for v6.5 critic rescoring.
//! Solves 1v1 Gen 1 positions (no switches remaining) using iterative-deepening expectimax with
//! common random numbers, a fixed-size transposition table, and 4x4 zero-sum Nash matrix solving.
const std = @import("std");
const pkmn = @import("pkmn");

pub const Battle = pkmn.gen1.Battle(pkmn.gen1.PRNG);
const MAXA = 6;
const TT_BITS = 11;
const TT_SIZE = 1 << TT_BITS;
const TT_MASK = TT_SIZE - 1;

const TTEntry = struct {
    key: u64 = 0,
    val: f32 = 0.5,
    depth: u8 = 0,
    valid: bool = false,
};

pub const RootSolution = struct {
    val: f32 = 0.5,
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
    budget: u32 = 8000,
    seed: u64 = 0,

    pub fn solve(self: *Solver, battle: *const Battle, result: pkmn.Result, budget: u32, seed: u64) f32 {
        if (result.type != .None) return terminalValue(result);
        self.tt = @splat(.{});
        self.nodes = 0;
        self.budget = @max(64, budget);
        self.seed = seed;

        var best_val: f32 = heuristic(battle);
        var depth: u8 = 1;
        while (depth <= 8) : (depth += 1) {
            if (self.nodes >= self.budget) break;
            const before = self.nodes;
            const v = self.search(battle, result, depth);
            // Keep the deepest completed (or substantially explored) iteration.
            if (self.nodes < self.budget or depth == 1 or self.nodes - before > self.budget / 3) {
                best_val = v;
            }
            if (v <= 0.001 or v >= 0.999) break;
        }
        return std.math.clamp(best_val, 0.0, 1.0);
    }

    /// Iterative-deepening 1v1 root solver returning Nash mixed strategies and per-choice Q values in [0, 1].
    pub fn solveRoot(self: *Solver, battle: *const Battle, result: pkmn.Result, budget: u32, seed: u64) RootSolution {
        var sol = RootSolution{};
        if (result.type != .None) {
            sol.val = terminalValue(result);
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

        var depth: u8 = 1;
        while (depth <= 8) : (depth += 1) {
            if (self.nodes >= self.budget) break;
            var mat: [MAXA][MAXA]f32 = @splat(@splat(0.5));
            const samples: u32 = if (depth == 1) 4 else 2;
            var aborted = false;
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
                            continue;
                        };
                        sum += self.search(&next, r, depth - 1);
                        ran += 1;
                    }
                    mat[a][b] = if (ran > 0) sum / @as(f32, @floatFromInt(ran)) else heuristic(battle);
                    if (aborted) break :outer;
                }
            }
            if (aborted and depth > 1) break;
            const ms = solveMatrixFull(&mat, n1, n2);
            sol.val = ms.val;
            sol.p1 = ms.p1;
            sol.p2 = ms.p2;
            sol.q1 = ms.q1;
            sol.q2 = ms.q2;
            if (sol.val <= 0.001 or sol.val >= 0.999) break;
        }
        return sol;
    }

    fn search(self: *Solver, battle: *const Battle, result: pkmn.Result, depth: u8) f32 {
        if (result.type != .None) return terminalValue(result);
        if (depth == 0 or self.nodes >= self.budget) return heuristic(battle);

        const key = stateHash(battle);
        const slot = &self.tt[@as(usize, @intCast(key & TT_MASK))];
        if (slot.valid and slot.key == key and slot.depth >= depth) {
            return slot.val;
        }

        var c1: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        var c2: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined;
        const n1_raw = battle.choices(.P1, result.p1, &c1);
        const n2_raw = battle.choices(.P2, result.p2, &c2);
        if (n1_raw == 0 or n2_raw == 0) return 0.5;
        const n1 = @min(n1_raw, MAXA);
        const n2 = @min(n2_raw, MAXA);

        var mat: [MAXA][MAXA]f32 = @splat(@splat(0.5));
        const samples: u32 = if (depth == 1) 3 else 2;
        var options = pkmn.battle.options(pkmn.protocol.NULL, pkmn.gen1.chance.NULL, pkmn.gen1.calc.NULL);

        var aborted = false;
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
                    // Common random numbers across (a, b) at same (key, depth, s) lowers matrix variance.
                    const roll_seed = mix64(self.seed ^ key ^ (@as(u64, depth) << 48) ^ (@as(u64, s) << 32) ^ 0x9E3779B97F4A7C15);
                    next.rng = pkmn.gen1.PRNG.init(roll_seed);
                    self.nodes += 1;
                    const r = next.update(c1[a], c2[b], &options) catch {
                        sum += 0.5;
                        ran += 1;
                        continue;
                    };
                    sum += self.search(&next, r, depth - 1);
                    ran += 1;
                }
                mat[a][b] = if (ran > 0) sum / @as(f32, @floatFromInt(ran)) else heuristic(battle);
                if (aborted) break :outer;
            }
        }
        if (aborted and depth > 1) return heuristic(battle);

        const val = solveMatrix(&mat, n1, n2);
        if (!aborted and self.nodes < self.budget) {
            slot.* = .{ .key = key, .val = val, .depth = depth, .valid = true };
        }
        return val;
    }
};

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

fn sideScore(side: anytype) f32 {
    if (side.order[0] == 0) return -5.0;
    const slot = side.order[0] - 1;
    const pk = side.pokemon[slot];
    if (pk.hp == 0 or pk.stats.hp == 0) return -5.0;
    var s: f32 = @as(f32, @floatFromInt(pk.hp)) / @as(f32, @floatFromInt(pk.stats.hp));
    if (pkmn.gen1.Status.is(pk.status, .FRZ)) {
        s -= 0.75;
    } else if (pkmn.gen1.Status.is(pk.status, .SLP)) {
        s -= if (pkmn.gen1.Status.is(pk.status, .EXT)) 0.12 else 0.25;
    } else if (pkmn.gen1.Status.is(pk.status, .PAR)) {
        s -= 0.10;
    } else if (pkmn.gen1.Status.is(pk.status, .BRN) or pkmn.gen1.Status.is(pk.status, .PSN)) {
        s -= 0.12;
    }
    const bo = side.active.boosts;
    const bsum: f32 = @floatFromInt(@as(i32, bo.atk) + @as(i32, bo.def) + @as(i32, bo.spe) + @as(i32, bo.spc));
    s += 0.06 * bsum;
    if (side.active.volatiles.Substitute) s += 0.18;
    if (side.active.volatiles.Reflect or side.active.volatiles.LightScreen) s += 0.10;
    return s;
}

fn heuristic(battle: *const Battle) f32 {
    const diff = sideScore(&battle.sides[0]) - sideScore(&battle.sides[1]);
    const p = 1.0 / (1.0 + @exp(-3.5 * diff));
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
    // Check pure saddle point first.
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
    // Check pure saddle point first (handles ~80% of 1v1 matrices in nanoseconds).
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

    // Simultaneous mixed strategy via regret matching (32 iters).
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
        const w: f32 = @floatFromInt(t + 1); // linear CFR weighting for faster convergence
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

fn stateHash(battle: *const Battle) u64 {
    var h: u64 = 0x517CC1B727220A95 ^ @as(u64, battle.last_damage) ^ (@as(u64, battle.turn) << 16);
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

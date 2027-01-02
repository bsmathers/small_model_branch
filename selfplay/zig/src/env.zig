//! The self-play environment: many Gen 1 OU games on the pkmn engine at once, as a C library loaded into the training process
//! (selfplay/py/pkrl.py, ctypes). Each call writes every pending decision straight into caller-owned arrays (NumPy, pinned):
//! no processes, no serialization, no allocation per step.
//!
//! Rows: game g's player p is row 2g + p. A row is valid when that player has a decision this step; then it holds
//!   ids, floats   the board input (the 1.3M model's rmodel.Input, flattened: the native feature code rnative.zig, exact
//!                 against the Python pipeline; the "last" fields are present but the new model does not read them), then in
//!                 floats[BOARD_FLOATS..] the damage matrix (rnative.damageMatrix: every own Pokemon against every revealed
//!                 opponent, both ways; public information)
//!   events        the log since the player's previous decision (events.zig rows, at most MAX_EVENTS, the latest kept)
//!   legal         a mask over the 9 policy slots: 0-3 the active Pokemon's moves sorted by name, 4-8 the reserves sorted by
//!                 species (the order of the board's own Pokemon), the pointer head's options
//!   forced        one legal option (no policy decision; the model still steps its state)
//!   first         the player's first decision of a new game (the model starts from a zero state)
//!   priv_ids, priv_floats  training labels the player must NOT see (targets and the privileged critic's input only): the
//!                 opponent's true team in its battle order, per Pokemon [species, 4 moves, status category] (model ids) and
//!                 [exact HP fraction, seen by this player, active]
//! Per game: ended (the game finished this step; its outcome, from P1's side: 1 won, -1 lost, 0 tie or cut off) and turn.
//!
//! pkrl_branch: counterfactual steps. For each job (game, player, the player's slot, the opponent's slot, a dice seed), a copy
//! of the game is stepped with those choices and the player's next observation (or the game's end) is written to a scratch
//! set of buffers, one row per job; the real games are unchanged. Seed 0 keeps the game's own dice (it then reproduces the
//! real step exactly).
//! A finished game starts again at once with new teams, its new rows written in the same call.
//!
//! Actions: one byte per row, the chosen slot (ignored for invalid and forced rows). An illegal slot plays the first legal
//! option and is counted (stats.invalid_actions).
const std = @import("std");
const pkmn = @import("pkmn");
const H = @import("harness");
const events = @import("events.zig");
const eg1v1 = @import("endgame_1v1.zig");
/// (for tools: the event decoder, the team loader and the battle type)
pub const event_rows = events;
pub const team_loader = H.teams;
pub const BattleT = pkmn.gen1.Battle(pkmn.gen1.PRNG);
/// The protocol enums (for tools that print event rows).
pub const P = @import("protocol_enums.zig");

const rnative = H.rnative;
const know = H.know;
const rmodel = H.rmodel;
const teamsmod = H.teams;
const Battle = pkmn.gen1.Battle(pkmn.gen1.PRNG);

pub const MAX_EVENTS = 32;
pub const SLOTS = 9;
pub const PRIV_IDS = 6 * 6; // per opponent Pokemon: species, 4 moves, status category
pub const PRIV_FLOATS = 6 * 3; // per opponent Pokemon: exact HP fraction, seen, active
const NONE: u8 = 255;
const LOG_BYTES = 4096;

// ---------------------------------------------------------------- the board input, flattened

pub const IDS = 6 + 6 + 24 + 6 + 6 + 24 + 6;
pub const BOARD_FLOATS = 6 * 10 + 6 * 7 + @typeInfo(@FieldType(rmodel.Input, "last")).array.len + @typeInfo(@FieldType(rmodel.Input, "field")).array.len;
pub const DAMAGE_W = rnative.DAMAGE_W;
/// v4 public extra features: own (6 x 2: sleep elapsed, rest flag), opp (6 x 6: 4 revealed move PP fractions, sleep
/// elapsed, rest flag), field (15: own/opp confusion, bind/thrash/bide, disable elapsed ticks; own/opp effective speed;
/// own/opp non-Rest sleep clause, own/opp freeze clause, turn/100, own_faster speed comparison, opp_unseen_frac).
pub const EXTRA_W = 6 * 2 + 6 * 6 + 15;
pub const V12_HIST = 3;
pub const V12_HIST_DIM = 11;
/// v12 public symmetry + progress clock + compact 3-update non-action ring buffer:
///   [0..6)   own_revealed_mon[6]     (opponent has seen our slot s)
///   [6..30)  own_revealed_move[6,4]  (opponent has seen our move j on slot s)
///   [30]     turns_since_progress / 32.0 (capped at 1.0)
///   [31]     own_unrevealed_frac     ((6 - own_seen_n) / 6.0)
///   [32..65) 3 recent public updates x 11 features (most recent first)
///   [65]     hist_depth / 3.0
pub const V12_W = 6 + 24 + 2 + V12_HIST * V12_HIST_DIM + 1;
pub const FLOATS = BOARD_FLOATS + DAMAGE_W + EXTRA_W + V12_W;
/// Exact engine-hooked zero-mean chance martingale residuals per step (P1 POV):
///   [0..8]   P1: hit, crit, damage, paralyzed, confused, sec_low (<=26/256), sec_high (>26/256), sleep_wake, multi_hit
///   [9..17]  P2: same 9 channels
///   [18]     speed_tie (+0.5 if P1 won tie, -0.5 if P2 won tie)
pub const LUCK_M_DIM: usize = 19;

const N_SPECIES_ENUM = blk: {
    var top: usize = 0;
    for (@typeInfo(pkmn.gen1.Species).@"enum".fields) |f| top = @max(top, f.value);
    break :blk top + 1;
};

/// Persistent worker pool avoiding per-step pthread_create/join overhead.
const WorkerPool = struct {
    const MAX_WORKERS = 63;
    const WorkFn = *const fn (*anyopaque, usize) void;
    const WorkerArg = struct { pool: *WorkerPool, id: usize };

    threads: [MAX_WORKERS]?std.Thread = @splat(null),
    n_workers: usize = 0,
    work_fn: ?WorkFn = null,
    ctx: *anyopaque = undefined,
    active_total: usize = 1,

    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    remaining: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    sleeping: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    main_sleeping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond_work: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    cond_done: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    worker_args: [MAX_WORKERS]WorkerArg = undefined,

    fn create(allocator: std.mem.Allocator, total_threads: usize) !*WorkerPool {
        const pool = try allocator.create(WorkerPool);
        pool.* = .{};
        const want = if (total_threads > 1) @min(total_threads - 1, MAX_WORKERS) else 0;
        var spawned: usize = 0;
        for (0..want) |_| {
            pool.worker_args[spawned] = .{ .pool = pool, .id = spawned + 1 };
            if (std.Thread.spawn(.{}, workerMain, .{&pool.worker_args[spawned]})) |th| {
                pool.threads[spawned] = th;
                spawned += 1;
            } else |_| {
                break;
            }
        }
        pool.n_workers = spawned;
        return pool;
    }

    fn destroy(self: *WorkerPool, allocator: std.mem.Allocator) void {
        if (self.n_workers > 0) {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            self.stop.store(true, .seq_cst);
            _ = self.gen.fetchAdd(1, .seq_cst);
            _ = std.c.pthread_cond_broadcast(&self.cond_work);
            _ = std.c.pthread_mutex_unlock(&self.mutex);
            for (0..self.n_workers) |i| {
                if (self.threads[i]) |th| th.join();
            }
        }
        _ = std.c.pthread_cond_destroy(&self.cond_done);
        _ = std.c.pthread_cond_destroy(&self.cond_work);
        _ = std.c.pthread_mutex_destroy(&self.mutex);
        allocator.destroy(self);
    }

    fn workerMain(arg: *const WorkerArg) void {
        const self = arg.pool;
        const id = arg.id;
        var seen_gen: u32 = 0;
        while (true) {
            var g = self.gen.load(.acquire);
            if (g == seen_gen) {
                var spins: usize = 0;
                while (g == seen_gen and spins < 2000) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    g = self.gen.load(.acquire);
                }
            }
            if (g == seen_gen) {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                _ = self.sleeping.fetchAdd(1, .seq_cst);
                while (self.gen.load(.seq_cst) == seen_gen and !self.stop.load(.seq_cst)) {
                    _ = std.c.pthread_cond_wait(&self.cond_work, &self.mutex);
                }
                _ = self.sleeping.fetchSub(1, .seq_cst);
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                g = self.gen.load(.acquire);
            }
            if (self.stop.load(.acquire)) return;
            seen_gen = g;
            if (id < self.active_total) {
                self.work_fn.?(self.ctx, id);
            }
            if (self.remaining.fetchSub(1, .seq_cst) == 1) {
                if (self.main_sleeping.load(.seq_cst)) {
                    _ = std.c.pthread_mutex_lock(&self.mutex);
                    _ = std.c.pthread_cond_signal(&self.cond_done);
                    _ = std.c.pthread_mutex_unlock(&self.mutex);
                }
            }
        }
    }

    fn dispatch(self: *WorkerPool, total: usize, work_fn: WorkFn, ctx: *anyopaque) void {
        const used = @min(total, self.n_workers + 1);
        if (used <= 1) {
            work_fn(ctx, 0);
            return;
        }
        self.work_fn = work_fn;
        self.ctx = ctx;
        self.active_total = used;
        self.remaining.store(@intCast(self.n_workers), .seq_cst);
        _ = self.gen.fetchAdd(1, .seq_cst);
        if (self.sleeping.load(.seq_cst) > 0) {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            _ = std.c.pthread_cond_broadcast(&self.cond_work);
            _ = std.c.pthread_mutex_unlock(&self.mutex);
        }
        work_fn(ctx, 0);
        if (self.remaining.load(.acquire) != 0) {
            var spins: usize = 0;
            while (self.remaining.load(.acquire) != 0 and spins < 4000) : (spins += 1) {
                std.atomic.spinLoopHint();
            }
            if (self.remaining.load(.acquire) != 0) {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                self.main_sleeping.store(true, .seq_cst);
                while (self.remaining.load(.seq_cst) != 0) {
                    _ = std.c.pthread_cond_wait(&self.cond_done, &self.mutex);
                }
                self.main_sleeping.store(false, .seq_cst);
                _ = std.c.pthread_mutex_unlock(&self.mutex);
            }
        }
    }
};

fn isStatusOrSetupMove(m: pkmn.gen1.Move) bool {
    if (m == .None or m == .SKIP_TURN) return false;
    return pkmn.gen1.Move.get(m).bp == 0 and !isDamagingMove(m);
}

fn isRecoveryMove(m: pkmn.gen1.Move) bool {
    return switch (m) {
        .Recover, .SoftBoiled, .Rest => true,
        else => false,
    };
}

fn recordPublicHistory(before: *const Battle, after: *const Battle, c0: pkmn.Choice, c1: pkmn.Choice, game: *Game) void {
    const acts = [2]pkmn.gen1.Move{
        rnative.actOf(before, after, 0, c0).executed,
        rnative.actOf(before, after, 1, c1).executed,
    };
    var hp_delta: [2]f32 = .{ 0.0, 0.0 };
    var switched: [2]f32 = .{ 0.0, 0.0 };
    var acted: [2]f32 = .{ 0.0, 0.0 };
    var status_mv: [2]f32 = .{ 0.0, 0.0 };
    var rec_mv: [2]f32 = .{ 0.0, 0.0 };
    var progress = false;
    var ev_flag: f32 = 0.0;
    for (0..2) |s| {
        const sb = &before.sides[s];
        const sa = &after.sides[s];
        const ord_b = sb.order[0];
        const ord_a = sa.order[0];
        if (ord_b != ord_a and ord_b != 0 and ord_a != 0) switched[s] = 1.0;
        if (acts[s] != .None and acts[s] != .SKIP_TURN) {
            acted[s] = 1.0;
            if (isRecoveryMove(acts[s])) rec_mv[s] = 1.0 else if (isStatusOrSetupMove(acts[s])) status_mv[s] = 1.0;
        }
        // Track the Pokemon active at end of turn (`ord_a`, catching switch-in damage/status/KOs),
        // falling back to `ord_b` only if no mon is active after the update.
        const track_ord = if (ord_a != 0) ord_a else ord_b;
        if (track_ord != 0) {
            const slot = track_ord - 1;
            const mb = &sb.pokemon[slot];
            const ma = &sa.pokemon[slot];
            const pb = @as(i32, @intCast(events.publicPct(mb.hp, mb.stats.hp)));
            const pa = @as(i32, @intCast(events.publicPct(ma.hp, ma.stats.hp)));
            hp_delta[s] = @as(f32, @floatFromInt(pa - pb)) / 100.0;
            if (pa == 0 and pb > 0) {
                progress = true;
                ev_flag = 1.0;
            }
            // Compare public status category (not raw sleep countdown bits) so sleeping turns don't trigger progress.
            if (events.statusCategory(mb.status) != events.statusCategory(ma.status)) {
                progress = true;
                ev_flag = 1.0;
            }
            if (pb - pa >= 15) progress = true;
        }
    }
    if (progress) {
        game.turns_since_progress = 0;
    } else if (after.turn > before.turn) {
        game.turns_since_progress +|= 1;
    }
    for (0..2) |p| {
        const q = 1 - p;
        var k: usize = V12_HIST - 1;
        while (k > 0) : (k -= 1) {
            game.hist[p][k] = game.hist[p][k - 1];
        }
        game.hist[p][0] = .{
            acted[p], switched[p], status_mv[p], rec_mv[p], hp_delta[p],
            acted[q], switched[q], status_mv[q], rec_mv[q], hp_delta[q],
            ev_flag,
        };
    }
    if (game.hist_len < V12_HIST) game.hist_len += 1;
}

fn extraFeatures(env: *const Env, tables: *const rnative.Tables, battle: *const Battle, k: *const know.Knowledge, el: *const Elapsed, opp_pub_binding: u8, opp_par_drops: u8, turn_offset: u16, p: usize, x: *const rmodel.Input) [EXTRA_W]f32 {
    var out: [EXTRA_W]f32 = @splat(0);
    const q = 1 - p;
    const own_side = &battle.sides[p];
    const opp_side = &battle.sides[q];
    // own: 6 x 2 (elapsed public sleep turns / 7, rest-sleep flag)
    for (0..6) |slot| {
        const sp_id = x.own_species[slot];
        if (sp_id == 0) continue;
        for (0..6) |m| {
            const mon = &own_side.pokemon[m];
            if (mon.species == .None or tables.species_id[@intFromEnum(mon.species)] != sp_id) continue;
            if (pkmn.gen1.Status.is(mon.status, .SLP)) {
                out[slot * 2] = @min(1.0, @as(f32, @floatFromInt(el.sleep[p][m])) / 7.0);
                out[slot * 2 + 1] = if (pkmn.gen1.Status.is(mon.status, .EXT)) 1.0 else 0.0;
            }
            break;
        }
    }
    // opp: 6 x 6 (4 revealed move remaining PP fractions from public knowledge.used, sleep elapsed / 7, rest flag)
    for (0..6) |slot| {
        const sp_id = x.opp_species[slot];
        if (sp_id == 0) continue;
        for (0..6) |m| {
            if (!k.seen[q][m]) continue;
            const mon = &opp_side.pokemon[m];
            if (mon.species == .None or tables.species_id[@intFromEnum(mon.species)] != sp_id) continue;
            for (0..4) |j| {
                const mv_id = x.opp_moves[slot][j];
                if (mv_id == 0) continue;
                for (k.moves[q][m], k.used[q][m]) |km, used| {
                    if (km == .None or tables.move_id[@intFromEnum(km)] != mv_id) continue;
                    const mx: u16 = @min(@as(u16, pkmn.gen1.Move.pp(km)) / 5 * 8, 61);
                    const rem: u16 = mx -| used;
                    out[12 + slot * 6 + j] = if (mx > 0) @as(f32, @floatFromInt(rem)) / @as(f32, @floatFromInt(mx)) else 0.0;
                    break;
                }
            }
            if (pkmn.gen1.Status.is(mon.status, .SLP)) {
                out[12 + slot * 6 + 4] = @min(1.0, @as(f32, @floatFromInt(el.sleep[q][m])) / 7.0);
                out[12 + slot * 6 + 5] = if (pkmn.gen1.Status.is(mon.status, .EXT)) 1.0 else 0.0;
            }
            break;
        }
    }
    // field: 15 (own/opp confusion, bind/thrash/bide, disable elapsed ticks; own/opp public effective speeds;
    // own/opp Sleep Clause & Freeze Clause active flags; turn/100; active speed order; opp unseen fraction)
    const own_v = own_side.active.volatiles;
    const opp_v = opp_side.active.volatiles;
    out[48] = if (own_v.Confusion) @min(1.0, @as(f32, @floatFromInt(el.confusion[p])) / 4.0) else 0.0;
    out[49] = if (opp_v.Confusion) @min(1.0, @as(f32, @floatFromInt(el.confusion[q])) / 4.0) else 0.0;
    out[50] = if (own_v.Binding or own_v.Thrashing or own_v.Bide) @min(1.0, @as(f32, @floatFromInt(el.attacks[p])) / 4.0) else 0.0;
    out[51] = if (opp_pub_binding > 0)
        @min(1.0, @as(f32, @floatFromInt(opp_pub_binding - 1)) / 4.0)
    else if (opp_v.Thrashing or opp_v.Bide)
        @min(1.0, @as(f32, @floatFromInt(el.attacks[q])) / 4.0)
    else
        0.0;
    out[52] = if (own_v.disable_move != 0) @min(1.0, @as(f32, @floatFromInt(el.disable[p])) / 8.0) else 0.0;
    out[53] = if (opp_v.disable_move != 0) @min(1.0, @as(f32, @floatFromInt(el.disable[q])) / 8.0) else 0.0;
    var own_spe: u16 = 0;
    var opp_spe: u16 = 0;
    if (own_side.order[0] > 0) {
        own_spe = own_side.active.stats.spe;
        out[54] = @as(f32, @floatFromInt(own_spe)) / 500.0;
    }
    if (opp_side.order[0] > 0) {
        const opp_act = &opp_side.pokemon[opp_side.order[0] - 1];
        const opp_sp = if (opp_side.active.species != .None) opp_side.active.species else opp_act.species;
        if (opp_sp != .None) {
            const base_spe = if (opp_act.level == 100)
                env.std_spe[@intFromEnum(opp_sp)]
            else
                pkmn.gen1.helpers.Pokemon.init(.{ .species = opp_sp, .moves = &.{.Splash}, .level = opp_act.level }).stats.spe;
            var spe = boostedStat(base_spe, opp_side.active.boosts.spe);
            var pd: u8 = 0;
            while (pd < opp_par_drops) : (pd += 1) spe = @max(1, spe / 4);
            opp_spe = spe;
            out[55] = @as(f32, @floatFromInt(spe)) / 500.0;
        }
    }
    var own_slp = false;
    var own_frz = false;
    for (0..6) |m| {
        const mon = &own_side.pokemon[m];
        if (mon.species == .None or mon.hp == 0) continue;
        if (pkmn.gen1.Status.is(mon.status, .SLP) and !pkmn.gen1.Status.is(mon.status, .EXT)) own_slp = true;
        if (pkmn.gen1.Status.is(mon.status, .FRZ)) own_frz = true;
    }
    var opp_slp = false;
    var opp_frz = false;
    var opp_seen_n: u8 = 0;
    for (0..6) |m| {
        if (!k.seen[q][m]) continue;
        opp_seen_n += 1;
        const mon = &opp_side.pokemon[m];
        if (mon.species == .None or mon.hp == 0) continue;
        if (pkmn.gen1.Status.is(mon.status, .SLP) and !pkmn.gen1.Status.is(mon.status, .EXT)) opp_slp = true;
        if (pkmn.gen1.Status.is(mon.status, .FRZ)) opp_frz = true;
    }
    out[56] = if (own_slp) 1.0 else 0.0;
    out[57] = if (opp_slp) 1.0 else 0.0;
    out[58] = if (own_frz) 1.0 else 0.0;
    out[59] = if (opp_frz) 1.0 else 0.0;
    out[60] = @min(1.0, @as(f32, @floatFromInt(@as(u32, battle.turn) + @as(u32, turn_offset))) / 100.0);
    out[61] = if (own_spe == 0 or opp_spe == 0) 0.0 else if (own_spe > opp_spe) 1.0 else if (own_spe == opp_spe) 0.5 else 0.0;
    out[62] = @as(f32, @floatFromInt(6 -| opp_seen_n)) / 6.0;
    return out;
}

fn v12Features(tables: *const rnative.Tables, battle: *const Battle, k: *const know.Knowledge, turns_since_progress: u16, hist: *const [V12_HIST][V12_HIST_DIM]f32, hist_len: u8, p: usize, x: *const rmodel.Input) [V12_W]f32 {
    var out: [V12_W]f32 = @splat(0);
    const own_side = &battle.sides[p];
    var own_seen_n: u8 = 0;
    for (0..6) |m| {
        if (k.seen[p][m]) own_seen_n += 1;
    }
    for (0..6) |slot| {
        const sp_id = x.own_species[slot];
        if (sp_id == 0) continue;
        for (0..6) |m| {
            const mon = &own_side.pokemon[m];
            if (mon.species == .None or tables.species_id[@intFromEnum(mon.species)] != sp_id) continue;
            if (k.seen[p][m]) {
                out[slot] = 1.0;
                for (0..4) |j| {
                    const mv_id = x.own_moves[slot][j];
                    if (mv_id == 0) continue;
                    for (k.moves[p][m]) |km| {
                        if (km != .None and tables.move_id[@intFromEnum(km)] == mv_id) {
                            out[6 + slot * 4 + j] = 1.0;
                            break;
                        }
                    }
                }
            }
            break;
        }
    }
    out[30] = @min(1.0, @as(f32, @floatFromInt(turns_since_progress)) / 32.0);
    out[31] = @as(f32, @floatFromInt(6 -| own_seen_n)) / 6.0;
    var o: usize = 32;
    for (0..V12_HIST) |u| {
        for (0..V12_HIST_DIM) |d_i| {
            out[o] = hist[u][d_i];
            o += 1;
        }
    }
    out[65] = @as(f32, @floatFromInt(@min(hist_len, V12_HIST))) / @as(f32, @floatFromInt(V12_HIST));
    return out;
}

const COMPACT_V12_W: usize = 30;
const COMPACT_FLOATS: usize = BOARD_FLOATS + EXTRA_W + COMPACT_V12_W; // 175 + 63 + 30 = 268

fn flattenCompactF16(x: *const rmodel.Input, extra: *const [EXTRA_W]f32, v12: *const [V12_W]f32, ids: []i16, out_f16: []f16) void {
    var i: usize = 0;
    for (x.own_species) |v| put(ids, &i, v);
    for (x.own_status) |v| put(ids, &i, v);
    for (x.own_moves) |m| for (m) |v| put(ids, &i, v);
    for (x.opp_species) |v| put(ids, &i, v);
    for (x.opp_status) |v| put(ids, &i, v);
    for (x.opp_moves) |m| for (m) |v| put(ids, &i, v);
    for ([_]u32{ x.last_own_move, x.last_opp_move, x.last_own_species, x.last_opp_species, x.last_own_status, x.last_opp_status }) |v| put(ids, &i, v);
    std.debug.assert(i == IDS);
    var j: usize = 0;
    for (x.own) |r| for (r) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    };
    for (x.opp) |r| for (r) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    };
    for (x.last) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    }
    for (x.field) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    }
    for (extra) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    }
    for (v12[0..COMPACT_V12_W]) |v| {
        out_f16[j] = @floatCast(v);
        j += 1;
    }
    std.debug.assert(j == COMPACT_FLOATS);
}

fn flatten(x: *const rmodel.Input, damage: *const [DAMAGE_W]f32, extra: *const [EXTRA_W]f32, v12: *const [V12_W]f32, ids: []i16, floats: []f32) void {
    var i: usize = 0;
    for (x.own_species) |v| put(ids, &i, v);
    for (x.own_status) |v| put(ids, &i, v);
    for (x.own_moves) |m| for (m) |v| put(ids, &i, v);
    for (x.opp_species) |v| put(ids, &i, v);
    for (x.opp_status) |v| put(ids, &i, v);
    for (x.opp_moves) |m| for (m) |v| put(ids, &i, v);
    for ([_]u32{ x.last_own_move, x.last_opp_move, x.last_own_species, x.last_opp_species, x.last_own_status, x.last_opp_status }) |v| put(ids, &i, v);
    std.debug.assert(i == IDS);
    var j: usize = 0;
    for (x.own) |r| for (r) |v| {
        floats[j] = v;
        j += 1;
    };
    for (x.opp) |r| for (r) |v| {
        floats[j] = v;
        j += 1;
    };
    for (x.last) |v| {
        floats[j] = v;
        j += 1;
    }
    for (x.field) |v| {
        floats[j] = v;
        j += 1;
    }
    std.debug.assert(j == BOARD_FLOATS);
    @memcpy(floats[BOARD_FLOATS..][0..DAMAGE_W], damage);
    @memcpy(floats[BOARD_FLOATS + DAMAGE_W ..][0..EXTRA_W], extra);
    @memcpy(floats[BOARD_FLOATS + DAMAGE_W + EXTRA_W ..][0..V12_W], v12);
}

fn put(ids: []i16, i: *usize, v: u32) void {
    ids[i.*] = @intCast(v);
    i.* += 1;
}

// ---------------------------------------------------------------- the C interface

pub const Layout = extern struct {
    ids: u32 = IDS,
    floats: u32 = FLOATS,
    max_events: u32 = MAX_EVENTS,
    fields: u32 = events.FIELDS,
    slots: u32 = SLOTS,
    priv_ids: u32 = PRIV_IDS,
    priv_floats: u32 = PRIV_FLOATS,
};

/// Caller-owned arrays, R = 2 x games rows.
pub const Buffers = extern struct {
    valid: [*]u8, // [R]
    forced: [*]u8, // [R]
    first: [*]u8, // [R]
    ids: [*]i16, // [R, IDS]
    floats: [*]f32, // [R, FLOATS]
    events: [*]u8, // [R, MAX_EVENTS, FIELDS]
    n_events: [*]u8, // [R]
    legal: [*]u8, // [R, SLOTS]
    ended: [*]u8, // [G]
    outcome: [*]i8, // [G]
    turn: [*]u16, // [G]
    priv_ids: [*]i16, // [R, PRIV_IDS]
    priv_floats: [*]f32, // [R, PRIV_FLOATS]
};

pub const Stats = extern struct {
    decisions: u64 = 0,
    games: u64 = 0,
    p1_wins: u64 = 0,
    ties: u64 = 0,
    cut_off: u64 = 0,
    invalid_actions: u64 = 0,
    dropped_events: u64 = 0,
    decode_errors: u64 = 0,
    engine_errors: u64 = 0,
};

const Player = struct {
    nodes: [3]rnative.Node = undefined,
    current: u8 = NONE,
    anchor: u8 = NONE,
    pending: [MAX_EVENTS]events.Row = undefined,
    n_pending: usize = 0,
    slot_choice: [SLOTS]u8 = @splat(NONE),
    choices: [pkmn.CHOICES_SIZE]pkmn.Choice = undefined,
    n_choices: usize = 0,
    row: bool = false, // a decision row this step
    parent: u8 = NONE, // the node the latest one was made from, and what it was given (hiddenInfoCheck)
    sent: rnative.Option = .{},
    last: [2]rnative.Act = .{ .{}, .{} },
    forced: bool = false,
    first: bool = true,
};

/// Public tick counts of the hidden random durations: how many times each counter has visibly ticked down since it was
/// drawn (each tick is public: a "fast asleep" / "is confused" message, a turn locked into Thrash, Bide or a binding
/// move, a turn the Disabled Pokemon acts). determinize resamples every hidden duration from its prior conditioned on
/// these (resampleDurations): the true remaining counters are information neither player has.
const Elapsed = struct {
    sleep: [2][6]u8 = .{ @splat(0), @splat(0) }, // (per side, per party slot: a benched sleeper keeps its count)
    confusion: [2]u8 = .{ 0, 0 },
    disable: [2]u8 = .{ 0, 0 },
    attacks: [2]u8 = .{ 0, 0 }, // (Thrash / Petal Dance, Bide or a binding move: whichever is running)
};

const Game = struct {
    battle: Battle = undefined,
    result: pkmn.Result = .{},
    knowledge: know.Knowledge = .{},
    elapsed: Elapsed = .{},
    public_damage: [2]u16 = .{ 0, 0 },
    public_binding: [2]u8 = .{ 0, 0 },
    public_brn_drops: [2]u8 = .{ 0, 0 },
    public_par_drops: [2]u8 = .{ 0, 0 },
    start_turn: u16 = 0,
    turn_offset: u16 = 0,
    turns_since_progress: u16 = 0,
    hist: [2][V12_HIST][V12_HIST_DIM]f32 = std.mem.zeroes([2][V12_HIST][V12_HIST_DIM]f32),
    hist_len: u8 = 0,
    team_ids: [2]i32 = .{ -1, -1 },
    team_probs: [2]f32 = .{ 0.0, 0.0 },
    rng: std.Random.DefaultPrng = undefined,
    players: [2]Player = .{ .{}, .{} },
    log: [LOG_BYTES]u8 = undefined,
    log_len: u16 = 0,
};

const MAX_POOLS = 4;
const SNAP_PER_SHARD = 256;

const EndgameSnap = struct {
    battle: Battle = undefined,
    result: pkmn.Result = .{},
    knowledge: know.Knowledge = .{},
    elapsed: Elapsed = .{},
    public_damage: [2]u16 = .{ 0, 0 },
    public_binding: [2]u8 = .{ 0, 0 },
    public_brn_drops: [2]u8 = .{ 0, 0 },
    public_par_drops: [2]u8 = .{ 0, 0 },
    turns_since_progress: u16 = 0,
    hist: [2][V12_HIST][V12_HIST_DIM]f32 = std.mem.zeroes([2][V12_HIST][V12_HIST_DIM]f32),
    hist_len: u8 = 0,
    parent_node: [2]?rnative.Node = .{ null, null },
    anchor_node: [2]?rnative.Node = .{ null, null },
    last: [2][2]rnative.Act = .{ .{ .{}, .{} }, .{ .{}, .{} } },
    sent: [2]rnative.Option = .{ .{}, .{} },
};

fn captureSnap(game: *const Game) EndgameSnap {
    var snap = EndgameSnap{
        .battle = game.battle,
        .result = game.result,
        .knowledge = game.knowledge,
        .elapsed = game.elapsed,
        .public_damage = game.public_damage,
        .public_binding = game.public_binding,
        .public_brn_drops = game.public_brn_drops,
        .public_par_drops = game.public_par_drops,
        .turns_since_progress = game.turns_since_progress,
        .hist = game.hist,
        .hist_len = game.hist_len,
    };
    for (0..2) |p| {
        const pl = &game.players[p];
        snap.last[p] = pl.last;
        snap.sent[p] = pl.sent;
        if (pl.parent != NONE) {
            var pn = pl.nodes[pl.parent];
            pn.game.prev_node = null;
            snap.parent_node[p] = pn;
            if (pl.anchor != NONE and pl.anchor != pl.parent) {
                var an = pl.nodes[pl.anchor];
                an.game.prev_node = null;
                snap.anchor_node[p] = an;
            }
        }
    }
    return snap;
}

fn restoreSnapPlayers(game: *Game, snap: *const EndgameSnap) void {
    game.players = .{ .{}, .{} };
    for (0..2) |p| {
        if (snap.parent_node[p]) |pn| {
            if (snap.anchor_node[p]) |an| {
                game.players[p].nodes[0] = an;
                game.players[p].nodes[0].game.prev_node = null;
                game.players[p].nodes[1] = pn;
                game.players[p].nodes[1].game.prev_node = &game.players[p].nodes[0];
                game.players[p].current = 1;
                game.players[p].anchor = 0;
            } else {
                game.players[p].nodes[0] = pn;
                game.players[p].nodes[0].game.prev_node = null;
                game.players[p].current = 0;
                game.players[p].anchor = 0;
            }
        }
    }
}

const SnapShard = struct {
    items: [SNAP_PER_SHARD]EndgameSnap = undefined,
    head: usize = 0,
    count: usize = 0,
};

fn isTrappingMove(m: pkmn.gen1.Move) bool {
    return switch (m) {
        .Wrap, .Bind, .FireSpin, .Clamp => true,
        else => false,
    };
}

/// Public partial-trapping hit count (0..4): 0 = not publicly trapping, 1..4 = hit #1..#4 so the trapped
/// opponent cannot see the engine's private remaining-duration counter (`volatiles.Binding`).
/// After hit #5 (max Gen 1 duration), resets to 0. Any switch, faint, non-trapping move, or miss resets to 0.
fn updatePublicBinding(before: *const Battle, after: *const Battle, c0: pkmn.Choice, c1: pkmn.Choice, prev: [2]u8) [2]u8 {
    var out: [2]u8 = .{ 0, 0 };
    const cs = [2]pkmn.Choice{ c0, c1 };
    for (0..2) |s| {
        const q = 1 - s;
        const sb = &before.sides[s];
        const sa = &after.sides[s];
        const fb = &before.sides[q];
        const fa = &after.sides[q];
        if (sb.order[0] == 0 or sa.order[0] == 0 or sb.order[0] != sa.order[0]) continue;
        if (fa.order[0] == 0) continue;
        if (sa.pokemon[sa.order[0] - 1].hp == 0 or fa.pokemon[fa.order[0] - 1].hp == 0) continue;
        const act = rnative.actOf(before, after, s, cs[s]);
        if (!isTrappingMove(act.executed)) continue;
        const foe_switched = fb.order[0] == 0 or fb.order[0] != fa.order[0];
        if (foe_switched) {
            // Trapped opponent switched out and trapper re-wrapped the incoming Pokemon (fresh 2-5 turn bind).
            out[s] = if (sa.active.volatiles.Binding) 1 else 0;
        } else if (sb.active.volatiles.Binding) {
            const next = prev[s] +| 1;
            out[s] = if (next >= 5) 0 else next;
        } else {
            out[s] = if (sa.active.volatiles.Binding) 1 else 0;
        }
    }
    return out;
}

fn publicTrapProb(uses: u8) f32 {
    return switch (uses) {
        1 => 1.0,
        2 => 5.0 / 8.0,
        3 => 2.0 / 5.0,
        4 => 0.5,
        else => 0.0,
    };
}

/// Public Gen 1 Burn/Paralysis stat-reapplication drop counts (0..8 for /2 burn Atk, 0..4 for /4 para Spe).
/// Uses ONLY public fields (order[0], hp==0, status, boosts, executed move) so zero hidden info can leak.
fn updatePublicStatusDrops(
    env: *const Env,
    before: *const Battle,
    after: *const Battle,
    c0: pkmn.Choice,
    c1: pkmn.Choice,
    brn: *[2]u8,
    par: *[2]u8,
) void {
    const cs = [2]pkmn.Choice{ c0, c1 };
    const acts = [2]pkmn.gen1.Move{
        rnative.actOf(before, after, 0, cs[0]).executed,
        rnative.actOf(before, after, 1, cs[1]).executed,
    };
    const haze = acts[0] == .Haze or acts[1] == .Haze;
    const prev_par = par.*;
    var foe_boosted: [2]bool = .{ false, false };
    for (0..2) |q| {
        const qb = &before.sides[q];
        const qa = &after.sides[q];
        // Rage and Transform never call statusModify on the opponent.
        if (qb.order[0] == 0 or qa.order[0] == 0 or acts[q] == .Rage or acts[q] == .Transform or qb.active.volatiles.Rage) continue;
        const q_same = qb.order[0] == qa.order[0];
        const ba = qa.active.boosts;
        const bb = if (q_same and !haze) qb.active.boosts else pkmn.gen1.Boosts{};
        foe_boosted[q] = (ba.atk > bb.atk) or (ba.def > bb.def) or (ba.spe > bb.spe) or (ba.spc > bb.spc) or (ba.evasion > bb.evasion);
    }
    for (0..2) |s| {
        const q = 1 - s;
        const sb = &before.sides[s];
        const sa = &after.sides[s];
        if (sa.order[0] == 0) {
            brn[s] = 0;
            par[s] = 0;
            continue;
        }
        const ma = &sa.pokemon[sa.order[0] - 1];
        if (ma.hp == 0) {
            brn[s] = 0;
            par[s] = 0;
            continue;
        }
        const has_brn = pkmn.gen1.Status.is(ma.status, .BRN);
        const has_par = pkmn.gen1.Status.is(ma.status, .PAR);
        const same = sb.order[0] == sa.order[0] and sb.order[0] != 0;
        const mb = if (same) &sb.pokemon[sb.order[0] - 1] else null;
        const had_brn = if (mb) |m| pkmn.gen1.Status.is(m.status, .BRN) else false;
        const had_par = if (mb) |m| pkmn.gen1.Status.is(m.status, .PAR) else false;
        const s_faster_pub = blk: {
            const qb = &before.sides[q];
            if (!same or qb.order[0] == 0) break :blk false;
            const ps = movePriority(acts[s]);
            const pq = movePriority(acts[q]);
            if (ps != pq) break :blk ps > pq;
            var spe_s = boostedStat(env.std_spe[@intFromEnum(sb.active.species)], sb.active.boosts.spe);
            var k_s: u8 = 0;
            while (k_s < prev_par[s]) : (k_s += 1) spe_s = @max(1, spe_s / 4);
            var spe_q = boostedStat(env.std_spe[@intFromEnum(qb.active.species)], qb.active.boosts.spe);
            var k_q: u8 = 0;
            while (k_q < prev_par[q]) : (k_q += 1) spe_q = @max(1, spe_q / 4);
            break :blk spe_s > spe_q;
        };
        var bd: u8 = 0;
        var pd: u8 = 0;
        if (haze) {
            // In Gen 1 (mechanics.zig:2049), Haze resets active stats to stored stats WITHOUT calling statusModify!
            // If `s` used faster Haze and slower `q` then inflicted BRN/PAR later in the turn, statusModify ran after Haze.
            bd = if (has_brn and !had_brn and acts[s] == .Haze and s_faster_pub) 1 else 0;
            pd = if (has_par and !had_par and acts[s] == .Haze and s_faster_pub) 1 else 0;
        } else if (!same) {
            bd = if (has_brn) 1 else 0;
            pd = if (has_par) 1 else 0;
        } else {
            bd = if (!has_brn) 0 else if (!had_brn or brn[s] == 0) 1 else brn[s];
            pd = if (!has_par) 0 else if (!had_par or par[s] == 0) 1 else par[s];
        }
        const ba = sa.active.boosts;
        const bb = if (same and !haze) sb.active.boosts else pkmn.gen1.Boosts{};
        // Own Atk/Spe boost recomputes that stat from unmodified base (wiping burn/para drop on that stat).
        // If `s` was NOT burned/paralyzed at turn start and boosted BEFORE receiving BRN/PAR later in the turn
        // (e.g. faster Agility + slower Thunder Wave), the newly applied status drop persists (`bd=1`/`pd=1`).
        if (ba.atk > bb.atk and (had_brn or !has_brn or !s_faster_pub)) bd = 0;
        if (ba.spe > bb.spe and (had_par or !has_par or !s_faster_pub)) pd = 0;
        // Unboosts on `s`: lowering Atk/Spe recomputes that stat then applies statusModify once;
        // lowering any OTHER stat on `s` re-applies statusModify onto the existing burned Atk / paralyzed Spe.
        const unboost_not_atk = (ba.def < bb.def) or (ba.spe < bb.spe) or (ba.spc < bb.spc) or (ba.accuracy < bb.accuracy);
        const unboost_not_spe = (ba.atk < bb.atk) or (ba.def < bb.def) or (ba.spc < bb.spc) or (ba.accuracy < bb.accuracy);
        if (has_brn) {
            if (ba.atk < bb.atk) {
                bd = 1;
            } else if (unboost_not_atk) {
                bd = @min(8, bd + 1);
            }
        }
        if (has_par) {
            if (ba.spe < bb.spe) {
                pd = 1;
            } else if (unboost_not_spe) {
                pd = @min(4, pd + 1);
            }
        }
        // Any non-Rage boost by foe `q` re-applies statusModify on `s`.
        if (foe_boosted[q]) {
            if (has_brn) bd = @min(8, bd + 1);
            if (has_par) pd = @min(4, pd + 1);
        }
        brn[s] = if (has_brn) bd else 0;
        par[s] = if (has_par) pd else 0;
    }
}

fn setPvBinding(pv: *rnative.PvList, on: bool) void {
    var has_idx: ?usize = null;
    for (pv.items[0..pv.len], 0..) |x, i| {
        if (x == .binding) {
            has_idx = i;
            break;
        }
    }
    if (on) {
        if (has_idx == null and pv.len < pv.items.len) {
            pv.items[pv.len] = .binding;
            pv.len += 1;
        }
    } else if (has_idx) |idx| {
        var k = idx;
        while (k + 1 < pv.len) : (k += 1) pv.items[k] = pv.items[k + 1];
        pv.len -= 1;
    }
}

fn isDamagingMove(m: pkmn.gen1.Move) bool {
    if (m == .None or m == .SKIP_TURN) return false;
    if (pkmn.gen1.Move.get(m).bp > 0) return true;
    return switch (m) {
        .SeismicToss, .NightShade, .SuperFang, .SonicBoom, .DragonRage, .Psywave, .Counter, .Bide, .Fissure, .Guillotine, .HornDrill, .Struggle => true,
        else => false,
    };
}

fn movePriority(m: pkmn.gen1.Move) i8 {
    return switch (m) {
        .QuickAttack => 1,
        .Counter => -1,
        else => 0,
    };
}

/// Publicly known `last_damage` (Gen 1 Counter memory) from player `p`'s perspective after `(c0, c1)`.
/// Only inspects the single public bit `after.last_damage == 0` plus public HP/move observations.
fn publicLastDamageFor(env: *const Env, before: *const Battle, after: *const Battle, c0: pkmn.Choice, c1: pkmn.Choice, p: usize, previous: u16) u16 {
    if (after.last_damage == 0) return 0;
    const q = 1 - p;
    const own_b = before.sides[p];
    const own_a = after.sides[p];
    const foe_b = before.sides[q];
    const foe_a = after.sides[q];
    var own_drop: u16 = 0;
    if (own_a.order[0] != 0) {
        const slot = own_a.order[0] - 1;
        own_drop = own_b.pokemon[slot].hp -| own_a.pokemon[slot].hp;
    }
    var foe_pct: u32 = 0;
    var foe_species: pkmn.gen1.Species = .None;
    if (foe_a.order[0] != 0) {
        const slot = foe_a.order[0] - 1;
        const was = events.publicPct(foe_b.pokemon[slot].hp, foe_b.pokemon[slot].stats.hp);
        const now = events.publicPct(foe_a.pokemon[slot].hp, foe_a.pokemon[slot].stats.hp);
        foe_pct = was -| now;
        foe_species = foe_a.pokemon[slot].species;
    }
    const act_own = rnative.actOf(before, after, p, if (p == 0) c0 else c1).executed;
    const act_foe = rnative.actOf(before, after, q, if (q == 0) c0 else c1).executed;
    const atk_own = isDamagingMove(act_own);
    const atk_foe = isDamagingMove(act_foe);
    if (!atk_own and !atk_foe and own_drop == 0 and foe_pct == 0) return previous;
    if (atk_foe and !atk_own and (act_foe == .SeismicToss or act_foe == .NightShade)) {
        const tgt_same = own_a.order[0] != 0 and own_a.order[0] == own_b.order[0];
        if (tgt_same and own_b.active.volatiles.Substitute) return 100;
        const own_hp_b: u16 = if (own_a.order[0] != 0) own_b.pokemon[own_a.order[0] - 1].hp else 100;
        return @min(100, own_hp_b);
    }
    const own_dmg_src = atk_foe or own_b.active.volatiles.Confusion;
    const foe_dmg_src = atk_own or foe_b.active.volatiles.Confusion;
    if (own_drop > 0 and foe_pct == 0) {
        if (own_dmg_src) return own_drop;
        // Creating a Substitute or taking passive Burn/Poison/Leech Seed damage does NOT zero Gen 1 last_damage.
        return previous;
    }
    if (foe_pct > 0 and own_drop == 0) {
        if (foe_dmg_src) {
            const top = env.std_hp[@intFromEnum(foe_species)];
            return @intCast(@max(1, foe_pct * top / 100));
        }
        return previous;
    }
    if (own_drop > 0 and foe_pct > 0) {
        if (!own_dmg_src and !foe_dmg_src) return previous;
        if (own_dmg_src and !foe_dmg_src) return own_drop;
        if (foe_dmg_src and !own_dmg_src) {
            const top = env.std_hp[@intFromEnum(foe_species)];
            return @intCast(@max(1, foe_pct * top / 100));
        }
        const p_own = movePriority(act_own);
        const p_foe = movePriority(act_foe);
        var own_second = false;
        if (p_own != p_foe) {
            own_second = p_own < p_foe;
        } else if (foe_b.order[0] != 0) {
            const fm = foe_b.pokemon[foe_b.order[0] - 1];
            const std_spe = env.std_spe[@intFromEnum(fm.species)];
            var foe_spe = boostedStat(std_spe, foe_b.active.boosts.spe);
            if (pkmn.gen1.Status.is(fm.status, .PAR)) foe_spe = @max(1, foe_spe / 4);
            own_second = own_b.active.stats.spe < foe_spe;
        }
        if (atk_foe and (!atk_own or !own_second)) return own_drop;
        const top = env.std_hp[@intFromEnum(foe_species)];
        return @intCast(@max(1, foe_pct * top / 100));
    }
    // after.last_damage != 0 (verified above), e.g. Recover/Rest after hit or Substitute absorbed hit: preserve previous.
    return previous;
}

pub const Env = struct {
    allocator: std.mem.Allocator,
    tables: *rnative.Tables,
    pools: [MAX_POOLS][]teamsmod.Team,
    n_pools: usize,
    pool_cdf: [MAX_POOLS]f32,
    pool_shares: [MAX_POOLS]f32 = @splat(0),
    pool_offsets: [MAX_POOLS]u32 = @splat(0),
    total_teams: u32 = 0,
    /// Optional per-team Exp3 sampling CDF/probs across all pools (empty => uniform within pool_cdf)
    team_cdf: []f64 = &.{},
    team_probs: []f32 = &.{},
    /// Per-game ended team metadata written by finish() before startGame() replaces game.team_ids
    ended_teams: [][2]i32 = &.{},
    ended_probs: [][2]f32 = &.{},
    /// Per-game exact zero-mean chance martingales from the most recent live battle.update() (P1 POV)
    step_luck: [][LUCK_M_DIM]f32 = &.{},
    games: []Game,
    threads: usize,
    max_turns: u32,
    stats: Stats = .{},
    /// pkrl_set_paired: games 2k and 2k+1 play the same two teams, sides swapped (evaluation), drawn from `pair_seed`
    paired: bool = false,
    pair_seed: u64 = 0,
    starts: []u32 = &.{},
    /// every pool Pokemon (all pools) by species: determinize's sets for a seen Pokemon's hidden moves and stats
    by_species: [][]pkmn.gen1.helpers.Pokemon = &.{},
    /// determinize samples whole pool teams first (pkrl_set_team_det; off: Pokemon by Pokemon only)
    team_det: bool = false,
    /// search trees' stored game states (pkrl_tree_*): node ids are the caller's
    tree: []Game = &.{},
    /// v6.5 mid/endgame synthetic scenario reservoir (lock-free per-worker shards)
    scenario_frac: f32 = 0.0,
    snap_shards: []SnapShard = &.{},
    /// Python-managed Prioritized Level Replay (PLR) middlegame snapshot archive
    snaps: []EndgameSnap = &.{},
    /// v6.5 rotating scan cursor for 1v1 exact rescoring
    rescore_cursor: usize = 0,
    /// Persistent worker pool for zero-spawn parallel stepping/rescoring/branching/tree calls
    worker_pool: *WorkerPool = undefined,
    /// Precomputed standard level-100 max-DV HP and Speed per species
    std_hp: [N_SPECIES_ENUM]u16 = @splat(0),
    std_spe: [N_SPECIES_ENUM]u16 = @splat(0),
    /// Optional stateless fast-path: skip protocol log serialization & event decoding (off by default)
    skip_events: bool = false,
    /// Optional search-tree fast-path: skip 6x6 damageMatrix & writePrivate inside pkrl_tree_* only
    /// (live env.step/reset still compute full damageMatrix so v11/Loxias/OakRby5 opponents stay exact!)
    skip_tree_damage: bool = false,
    /// Optional search-tree compact f16 mode: pack ONLY the 268 floats used by OakNano/OakPerceiver
    /// (own[60]+opp[42]+last[34]+field[39]+extra[63]+v12[0..30]) as f16 into bufs.floats (4.42x less bandwidth!)
    tree_compact_f16: bool = false,
    /// v12: probability of swapping a random bench slot into lead slot 0 on non-paired game starts
    random_lead_frac: f32 = 0.0,
    /// v12: probability of adding a random visual turn offset (500..850) to extra[60] (turn-count anti-shortcut)
    turn_offset_frac: f32 = 0.0,
    /// Reverse lookup tables (rmodel species/move ID -> engine enum) for belief-sampled determinization
    id_to_species: [256]pkmn.gen1.Species = @splat(.None),
    id_to_move: [256]pkmn.gen1.Move = @splat(.None),
};

var last_error: [256:0]u8 = @splat(0);

fn fail(comptime fmt: []const u8, args: anytype) void {
    _ = std.fmt.bufPrintZ(&last_error, fmt, args) catch {};
}

pub export fn pkrl_error() [*:0]const u8 {
    return &last_error;
}

pub export fn pkrl_layout(out: *Layout) void {
    out.* = .{};
}

/// `tables_dir`: an export's tables/ (duel/tools/export_recurrent.py); `teams_a` / `teams_b`: Showdown team folders ("" for
/// none), a game's team coming from A with probability `share_a`. `max_turns`: a game is cut off (a tie) after this turn.
pub export fn pkrl_create(n_games: u32, threads: u32, seed: u64, tables_dir: [*:0]const u8, teams_a: [*:0]const u8, teams_b: [*:0]const u8, share_a: f32, max_turns: u32) ?*Env {
    const da = std.mem.span(teams_a);
    const db = std.mem.span(teams_b);
    var dirs: [2][]const u8 = .{ da, db };
    var weights: [2]f32 = .{ share_a, 1.0 - share_a };
    const n: usize = if (db.len > 0) 2 else 1;
    if (n == 1) weights[0] = 1.0;
    return createMulti(n_games, threads, seed, std.mem.span(tables_dir), dirs[0..n], weights[0..n], max_turns) catch |e| {
        fail("pkrl_create: {s}", .{@errorName(e)});
        return null;
    };
}

/// Multi-pool creator supporting up to 4 Showdown team folders with arbitrary positive mixture weights (normalized to CDF).
pub export fn pkrl_create_multi(
    n_games: u32,
    threads: u32,
    seed: u64,
    tables_dir: [*:0]const u8,
    n_pools: u32,
    dirs_ptr: [*]const [*:0]const u8,
    weights_ptr: [*]const f32,
    max_turns: u32,
) ?*Env {
    if (n_pools == 0 or n_pools > MAX_POOLS) {
        fail("pkrl_create_multi: invalid n_pools {d}", .{n_pools});
        return null;
    }
    var dirs: [MAX_POOLS][]const u8 = undefined;
    var weights: [MAX_POOLS]f32 = undefined;
    for (0..n_pools) |k| {
        dirs[k] = std.mem.span(dirs_ptr[k]);
        weights[k] = weights_ptr[k];
    }
    return createMulti(n_games, threads, seed, std.mem.span(tables_dir), dirs[0..n_pools], weights[0..n_pools], max_turns) catch |e| {
        fail("pkrl_create_multi: {s}", .{@errorName(e)});
        return null;
    };
}

fn createMulti(n_games: u32, threads: u32, seed: u64, tables_dir: []const u8, dirs: []const []const u8, weights: []const f32, max_turns: u32) !*Env {
    const allocator = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const env = try allocator.create(Env);
    var pools: [MAX_POOLS][]teamsmod.Team = @splat(&.{});
    var w_clean: [MAX_POOLS]f32 = @splat(0);
    var n_loaded: usize = 0;
    var w_sum: f32 = 0;
    for (dirs, weights) |dir, wt| {
        if (dir.len == 0) continue;
        if (n_loaded >= MAX_POOLS) return error.TooManyPools;
        var stats = teamsmod.LoadStats{};
        pools[n_loaded] = try teamsmod.loadDir(allocator, io, dir, &stats);
        if (pools[n_loaded].len == 0) return error.EmptyTeamPool;
        const ww = @max(0.0, wt);
        w_clean[n_loaded] = ww;
        w_sum += ww;
        n_loaded += 1;
    }
    if (n_loaded == 0) return error.NoTeams;
    var cdf: [MAX_POOLS]f32 = @splat(1.0);
    var shares_norm: [MAX_POOLS]f32 = @splat(0);
    var offsets: [MAX_POOLS]u32 = @splat(0);
    var acc: f32 = 0;
    var off: u32 = 0;
    for (0..n_loaded) |k| {
        const sh = if (w_sum > 0) w_clean[k] / w_sum else 1.0 / @as(f32, @floatFromInt(n_loaded));
        shares_norm[k] = sh;
        acc += sh;
        cdf[k] = if (k + 1 == n_loaded) 1.0 else acc;
        offsets[k] = off;
        off += @intCast(pools[k].len);
    }
    const used_threads = @max(1, @min(threads, n_games));
    const wpool = try WorkerPool.create(allocator, @min(used_threads, 64));
    const ended_teams = try allocator.alloc([2]i32, n_games);
    const ended_probs = try allocator.alloc([2]f32, n_games);
    const step_luck = try allocator.alloc([LUCK_M_DIM]f32, n_games);
    @memset(ended_teams, .{ -1, -1 });
    @memset(ended_probs, .{ 0.0, 0.0 });
    @memset(step_luck, @splat(0));
    env.* = .{
        .allocator = allocator,
        .tables = try rnative.Tables.load(allocator, io, tables_dir),
        .pools = pools,
        .n_pools = n_loaded,
        .pool_cdf = cdf,
        .pool_shares = shares_norm,
        .pool_offsets = offsets,
        .total_teams = off,
        .ended_teams = ended_teams,
        .ended_probs = ended_probs,
        .step_luck = step_luck,
        .games = try allocator.alloc(Game, n_games),
        .threads = used_threads,
        .max_turns = max_turns,
        .pair_seed = seed ^ 0x9E3779B97F4A7C15,
        .starts = try allocator.alloc(u32, n_games),
        .worker_pool = wpool,
    };
    inline for (@typeInfo(pkmn.gen1.Species).@"enum".fields) |f| {
        const sp: pkmn.gen1.Species = @enumFromInt(f.value);
        if (sp != .None) {
            const pm = pkmn.gen1.helpers.Pokemon.init(.{ .species = sp, .moves = &.{.Splash}, .level = 100 });
            env.std_hp[f.value] = pm.stats.hp;
            env.std_spe[f.value] = pm.stats.spe;
            const rid = env.tables.species_id[f.value];
            if (rid > 0 and rid < env.id_to_species.len) env.id_to_species[rid] = sp;
        }
    }
    inline for (@typeInfo(pkmn.gen1.Move).@"enum".fields) |f| {
        const mv: pkmn.gen1.Move = @enumFromInt(f.value);
        if (mv != .None and mv != .SKIP_TURN) {
            const rid = env.tables.move_id[f.value];
            if (rid > 0 and rid < env.id_to_move.len) env.id_to_move[rid] = mv;
        }
    }
    @memset(env.starts, 0);
    {
        const n_species = @typeInfo(pkmn.gen1.Species).@"enum".fields.len;
        var counts = try allocator.alloc(usize, n_species);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (pools[0..n_loaded]) |pool| for (pool) |team| for (team.mons) |m| {
            counts[@intFromEnum(m.species)] += 1;
        };
        env.by_species = try allocator.alloc([]pkmn.gen1.helpers.Pokemon, n_species);
        for (env.by_species, counts) |*list, c| list.* = try allocator.alloc(pkmn.gen1.helpers.Pokemon, c);
        @memset(counts, 0);
        for (pools[0..n_loaded]) |pool| for (pool) |team| for (team.mons) |m| {
            const sp = @intFromEnum(m.species);
            env.by_species[sp][counts[sp]] = m;
            counts[sp] += 1;
        };
    }
    var root = std.Random.DefaultPrng.init(seed);
    for (env.games) |*g| {
        g.* = .{};
        g.rng = std.Random.DefaultPrng.init(root.random().int(u64));
    }
    return env;
}

/// Evaluation mode (before pkrl_reset): games 2k and 2k+1 get the same two teams with the sides swapped, each time they
/// start (their battles' random numbers differ). Needs an even number of games.
pub export fn pkrl_set_team_det(env: *Env, on: u32) void {
    env.team_det = on != 0;
}

pub export fn pkrl_set_paired(env: *Env, on: u32) void {
    env.paired = on != 0;
}

/// Skip battle protocol logging and event decoding (safe for stateless LoxiasModel with no recurrent opponent).
pub export fn pkrl_set_skip_events(env: *Env, on: u32) void {
    env.skip_events = on != 0;
}

/// Skip 6x6 damageMatrix + writePrivate on search-tree nodes only (live games keep full observations).
/// Huge CPU speedup for OakNano-1M / OakPerceiver-1M high-budget tree search!
pub export fn pkrl_set_skip_tree_damage(env: *Env, on: u32) void {
    env.skip_tree_damage = on != 0;
}

/// Pack search-tree observations into compact 268 x f16 floats (536 bytes/row vs 2368 bytes/row; 4.42x less PCIe).
/// Automatically implies skip_tree_damage on tree nodes; live games keep full 592 x f32 observations!
pub export fn pkrl_set_tree_compact_f16(env: *Env, on: u32) void {
    env.tree_compact_f16 = on != 0;
    if (env.tree_compact_f16) env.skip_tree_damage = true;
}

/// v12: Randomly permute lead slot 0 with a bench slot on `frac` of non-paired games (anti-collapse lead diversity).
pub export fn pkrl_set_random_lead_frac(env: *Env, frac: f32) void {
    env.random_lead_frac = std.math.clamp(frac, 0.0, 1.0);
}

/// v12: Randomly add visual turn offset 500..850 to `turn/100` obs float on `frac` of non-paired games (anti-shortcut).
pub export fn pkrl_set_turn_offset_frac(env: *Env, frac: f32) void {
    env.turn_offset_frac = std.math.clamp(frac, 0.0, 1.0);
}

/// Enable v6.5 mid/endgame scenario reservoir (0.0 disables). Allocates per-thread ring buffers lazily.
pub export fn pkrl_set_scenario_frac(env: *Env, frac: f32) i32 {
    env.scenario_frac = std.math.clamp(frac, 0.0, 0.9);
    if (env.scenario_frac > 0 and env.snap_shards.len == 0) {
        const n_shards = @min(env.threads, 64);
        env.snap_shards = env.allocator.alloc(SnapShard, n_shards) catch {
            fail("pkrl_set_scenario_frac: OutOfMemory", .{});
            return -1;
        };
        for (env.snap_shards) |*s| s.* = .{};
    }
    return 0;
}

/// Reserve `cap` snapshot slots for Python-managed PLR middlegame state-reset curriculum.
pub export fn pkrl_snap_reserve(env: *Env, cap: u32) i32 {
    if (env.snaps.len > 0) env.allocator.free(env.snaps);
    env.snaps = &.{};
    if (cap == 0) return 0;
    env.snaps = env.allocator.alloc(EndgameSnap, cap) catch {
        fail("pkrl_snap_reserve: OutOfMemory", .{});
        return -1;
    };
    return 0;
}

/// Save `n` live games `game_ids[k]` into snapshot archive slots `snap_ids[k]`.
pub export fn pkrl_snap_save(env: *Env, n: u32, snap_ids: [*]const u32, game_ids: [*]const u32) i32 {
    for (0..n) |k| {
        const sid = snap_ids[k];
        const gid = game_ids[k];
        if (sid >= env.snaps.len or gid >= env.games.len) {
            fail("pkrl_snap_save: bad index sid={d} gid={d} (snaps={d} games={d})", .{ sid, gid, env.snaps.len, env.games.len });
            return -1;
        }
        const game = &env.games[gid];
        env.snaps[sid] = captureSnap(game);
    }
    return 0;
}

/// Restore `n` snapshot slots `snap_ids[k]` into live games `game_ids[k]` with fresh PRNG seeds `seeds[k]`,
/// refreshing those games' observations in `bufs` in place without disturbing other games.
pub export fn pkrl_snap_restore(env: *Env, n: u32, game_ids: [*]const u32, snap_ids: [*]const u32, seeds: [*]const u64, bufs: *const Buffers) i32 {
    var job: Job = .{ .env = env, .actions = null, .bufs = bufs, .lo = 0, .hi = 0 };
    for (0..n) |k| {
        const gid = game_ids[k];
        const sid = snap_ids[k];
        if (gid >= env.games.len or sid >= env.snaps.len) {
            fail("pkrl_snap_restore: bad index gid={d} sid={d} (games={d} snaps={d})", .{ gid, sid, env.games.len, env.snaps.len });
            return -1;
        }
        const snap = &env.snaps[sid];
        const game = &env.games[gid];
        env.starts[gid] +%= 1;
        game.battle = snap.battle;
        game.battle.rng = pkmn.gen1.PRNG.init(seeds[k]);
        game.result = snap.result;
        game.knowledge = snap.knowledge;
        game.elapsed = snap.elapsed;
        game.public_damage = snap.public_damage;
        game.public_binding = snap.public_binding;
        game.public_brn_drops = snap.public_brn_drops;
        game.public_par_drops = snap.public_par_drops;
        game.start_turn = game.battle.turn;
        game.turn_offset = 0;
        game.turns_since_progress = snap.turns_since_progress;
        game.hist = snap.hist;
        game.hist_len = snap.hist_len;
        game.team_ids = .{ -1, -1 };
        game.team_probs = .{ 0.0, 0.0 };
        env.step_luck[gid] = @splat(0);
        restoreSnapPlayers(game, snap);
        for (0..2) |p| {
            const r = 2 * gid + p;
            bufs.valid[r] = 0;
            bufs.forced[r] = 0;
            bufs.first[r] = 0;
            bufs.n_events[r] = 0;
            observePlayer(&job, game, p, snap.last[p], snap.sent, r, false) catch |e| {
                fail("pkrl_snap_restore: {s}", .{@errorName(e)});
                return -1;
            };
        }
        bufs.turn[gid] = @intCast(@min(game.battle.turn, 65535));
    }
    return 0;
}

pub export fn pkrl_destroy(env: *Env) void {
    env.worker_pool.destroy(env.allocator);
    if (env.by_species.len > 0) {
        for (env.by_species) |list| env.allocator.free(list);
        env.allocator.free(env.by_species);
    }
    if (env.snap_shards.len > 0) env.allocator.free(env.snap_shards);
    if (env.snaps.len > 0) env.allocator.free(env.snaps);
    if (env.tree.len > 0) env.allocator.free(env.tree);
    if (env.team_cdf.len > 0) env.allocator.free(env.team_cdf);
    if (env.team_probs.len > 0) env.allocator.free(env.team_probs);
    if (env.ended_teams.len > 0) env.allocator.free(env.ended_teams);
    if (env.ended_probs.len > 0) env.allocator.free(env.ended_probs);
    if (env.step_luck.len > 0) env.allocator.free(env.step_luck);
    env.allocator.free(env.starts);
    env.allocator.free(env.games);
    env.allocator.destroy(env);
}

/// Total number of teams across all loaded pools.
pub export fn pkrl_total_teams(env: *Env) u32 {
    return env.total_teams;
}

/// Set per-team sampling weights (Exp3) across all `total_teams` teams (ordered by pool 0..n_pools-1).
/// Pass `n == 0` to clear custom weights and revert to pool_cdf + uniform.
pub export fn pkrl_set_team_weights(env: *Env, weights: [*]const f32, n: u32) i32 {
    if (n == 0) {
        if (env.team_cdf.len > 0) {
            env.allocator.free(env.team_cdf);
            env.team_cdf = &.{};
        }
        if (env.team_probs.len > 0) {
            env.allocator.free(env.team_probs);
            env.team_probs = &.{};
        }
        return 0;
    }
    if (n != env.total_teams) {
        fail("pkrl_set_team_weights: n={d} != total_teams={d}", .{ n, env.total_teams });
        return -1;
    }
    const count: usize = @intCast(n);
    var sum: f64 = 0.0;
    for (0..count) |i| {
        const w: f64 = @max(0.0, @as(f64, weights[i]));
        sum += w;
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) {
        fail("pkrl_set_team_weights: non-positive weight sum", .{});
        return -1;
    }
    if (env.team_cdf.len != count) {
        if (env.team_cdf.len > 0) env.allocator.free(env.team_cdf);
        if (env.team_probs.len > 0) env.allocator.free(env.team_probs);
        env.team_cdf = env.allocator.alloc(f64, count) catch {
            env.team_cdf = &.{};
            env.team_probs = &.{};
            fail("pkrl_set_team_weights: OutOfMemory", .{});
            return -1;
        };
        env.team_probs = env.allocator.alloc(f32, count) catch {
            env.allocator.free(env.team_cdf);
            env.team_cdf = &.{};
            env.team_probs = &.{};
            fail("pkrl_set_team_weights: OutOfMemory", .{});
            return -1;
        };
    }
    var acc: f64 = 0.0;
    for (0..count) |i| {
        const p: f64 = @max(0.0, @as(f64, weights[i])) / sum;
        acc += p;
        env.team_probs[i] = @floatCast(p);
        env.team_cdf[i] = if (i + 1 == count) 1.0 else acc;
    }
    return 0;
}

/// Copy per-game ended team IDs [n_games, 2] and draw probabilities [n_games, 2] from the most recent step.
pub export fn pkrl_read_ended_teams(env: *Env, out_teams: [*]i32, out_probs: [*]f32) void {
    for (0..env.games.len) |g| {
        out_teams[2 * g] = env.ended_teams[g][0];
        out_teams[2 * g + 1] = env.ended_teams[g][1];
        out_probs[2 * g] = env.ended_probs[g][0];
        out_probs[2 * g + 1] = env.ended_probs[g][1];
    }
}

/// Dimension of per-game exact chance martingale vector (LUCK_M_DIM = 19).
pub export fn pkrl_luck_dim() u32 {
    return LUCK_M_DIM;
}

/// Copy per-game exact chance martingales [n_games, LUCK_M_DIM] (P1 POV) from the most recent step.
pub export fn pkrl_read_step_luck(env: *Env, out: [*]f32) void {
    for (0..env.games.len) |g| {
        const dst = out[g * LUCK_M_DIM .. (g + 1) * LUCK_M_DIM];
        @memcpy(dst, &env.step_luck[g]);
    }
}

/// Export raw battle struct [G, 384], result [G], raw protocol log [G, 4096], log_len [G],
/// and per-row choice bytes [2*G, 9] for exact external oak rby5 encoding in evaluate.py.
pub export fn pkrl_read_rby5_raw(
    env: *Env,
    battles_out: [*]u8,
    results_out: [*]u8,
    logs_out: [*]u8,
    log_lens_out: [*]u16,
    slot_choices_out: [*]u8,
) void {
    const BSIZE = @sizeOf(Battle);
    comptime std.debug.assert(BSIZE == 384);
    comptime std.debug.assert(@sizeOf(pkmn.Result) == 1);
    for (env.games, 0..) |*game, g| {
        const b_bytes: *const [BSIZE]u8 = @ptrCast(&game.battle);
        @memcpy(battles_out[g * BSIZE .. (g + 1) * BSIZE], b_bytes);
        results_out[g] = @bitCast(game.result);
        const ll: usize = @min(@as(usize, game.log_len), LOG_BYTES);
        log_lens_out[g] = @intCast(ll);
        if (ll > 0) {
            @memcpy(logs_out[g * LOG_BYTES .. g * LOG_BYTES + ll], game.log[0..ll]);
        }
        for (0..2) |p| {
            const pl = &game.players[p];
            const r = 2 * g + p;
            for (0..SLOTS) |s| {
                const ci = pl.slot_choice[s];
                slot_choices_out[r * SLOTS + s] = if (ci != NONE and ci < pl.n_choices) @bitCast(pl.choices[ci]) else 0;
            }
        }
    }
}

/// The number of teams loaded into each pool (A, B).
pub export fn pkrl_pool_sizes(env: *Env, out: *[2]u32) void {
    out.* = .{ @intCast(env.pools[0].len), @intCast(env.pools[1].len) };
}

/// The number of teams loaded into all pools (up to 4).
pub export fn pkrl_pool_sizes_multi(env: *Env, out: *[MAX_POOLS]u32) void {
    for (0..MAX_POOLS) |k| out[k] = @intCast(env.pools[k].len);
}

pub export fn pkrl_stats(env: *Env, out: *Stats) void {
    out.* = env.stats;
}

/// Starts every game; writes the first rows.
pub export fn pkrl_reset(env: *Env, bufs: *const Buffers) i32 {
    return run(env, null, null, bufs);
}

/// Plays one step of every game with `actions` (one slot per row); writes the next rows.
pub export fn pkrl_step(env: *Env, actions: [*]const u8, bufs: *const Buffers) i32 {
    return run(env, actions, null, bufs);
}

/// Plays one step with optional per-game early resignation (`resign[g]`: +1 = P1 wins, -1 = P2 wins, 0 = play on).
pub export fn pkrl_step_resign(env: *Env, actions: [*]const u8, resign: [*]const i8, bufs: *const Buffers) i32 {
    return run(env, actions, resign, bufs);
}

/// Parallel exact 1v1 endgame rescoring: scans active 1v1 games (up to `max_positions`), solves each
/// with a simultaneous-move expectimax/Nash solver (`node_budget` engine updates per position), and writes
/// `(row_idx, expected_score)` pairs for both P1 and P2 into `out_rows` / `out_vals`. Returns count of rows written.
pub export fn pkrl_rescore_1v1(
    env: *Env,
    max_positions: u32,
    node_budget: u32,
    out_rows: [*]u32,
    out_vals: [*]f32,
) u32 {
    const cap: usize = @min(@as(usize, max_positions), 64);
    if (cap == 0 or env.games.len == 0) return 0;
    var picked: [64]usize = undefined;
    var n_pick: usize = 0;
    const total = env.games.len;
    var scanned: usize = 0;
    var idx = env.rescore_cursor % total;
    while (scanned < total and n_pick < cap) : (scanned += 1) {
        const g = &env.games[idx];
        if (g.result.type == .None and g.players[0].row and g.players[1].row and eg1v1.is1v1(&g.battle)) {
            picked[n_pick] = idx;
            n_pick += 1;
        }
        idx += 1;
        if (idx == total) idx = 0;
    }
    env.rescore_cursor = idx;
    if (n_pick == 0) return 0;

    var results: [64]?f32 = @splat(null);
    const RescoreJob = struct {
        env: *Env,
        picked: []const usize,
        results: []?f32,
        budget: u32,
        seed_base: u64,
        fn runJob(j: *@This()) void {
            var solver = eg1v1.Solver{};
            for (j.picked, 0..) |gi, k| {
                const g = &j.env.games[gi];
                j.results[k] = solver.solveExact(&g.battle, g.result, j.budget, j.seed_base +% @as(u64, gi) *% 0x9E3779B97F4A7C15);
            }
        }
    };
    const n_thr = @min(@min(env.threads, 8), n_pick);
    var rjobs: [8]RescoreJob = undefined;
    const seed_base = env.pair_seed ^ @as(u64, @intCast(env.stats.decisions));
    for (0..n_thr) |t| {
        const lo = n_pick * t / n_thr;
        const hi = n_pick * (t + 1) / n_thr;
        rjobs[t] = .{ .env = env, .picked = picked[lo..hi], .results = results[lo..hi], .budget = node_budget, .seed_base = seed_base };
    }
    const Dispatch = struct {
        fn call(raw: *anyopaque, k: usize) void {
            const arr: *[8]RescoreJob = @ptrCast(@alignCast(raw));
            RescoreJob.runJob(&arr[k]);
        }
    };
    env.worker_pool.dispatch(n_thr, Dispatch.call, @ptrCast(&rjobs));

    var written: usize = 0;
    for (0..n_pick) |k| {
        const v = results[k] orelse continue;
        const gi = picked[k];
        out_rows[written] = @intCast(2 * gi);
        out_vals[written] = v;
        out_rows[written + 1] = @intCast(2 * gi + 1);
        out_vals[written + 1] = 1.0 - v;
        written += 2;
    }
    return @intCast(written);
}

/// Zero-leak exact 1v1 solver on determinized tree nodes `env.tree[node_ids[i]]`.
/// Only reads determinized tree copies (never `env.games`). For each node `i` whose battle is 1v1
/// and non-terminal with an unforced decision for `sides[i]`, solves with `eg1v1.Solver.solveRoot`
/// and writes `out_solved[i]=1`, `out_vals[i]` in [0,1], `out_pol[9i..9i+9]`, and `out_q[9i..9i+9]`.
pub export fn pkrl_solve_1v1_nodes(
    env: *Env,
    n_u32: u32,
    node_ids: [*]const i32,
    sides: [*]const u8,
    seeds: [*]const u64,
    node_budget: u32,
    out_solved: [*]u8,
    out_vals: [*]f32,
    out_pol: [*]f32,
    out_q: [*]f32,
) u32 {
    const n: usize = @intCast(n_u32);
    if (n == 0 or env.tree.len == 0) return 0;
    var active_idx: [512]usize = undefined;
    var n_act: usize = 0;
    for (0..n) |i| {
        out_solved[i] = 0;
        out_vals[i] = 0.5;
        for (0..SLOTS) |s| {
            out_pol[i * SLOTS + s] = 0.0;
            out_q[i * SLOTS + s] = 0.5;
        }
        const nid = node_ids[i];
        if (nid < 0 or @as(usize, @intCast(nid)) >= env.tree.len) continue;
        const g = &env.tree[@intCast(nid)];
        const side: usize = @min(@as(usize, sides[i]), 1);
        if (g.result.type == .None and g.players[side].row and !g.players[side].forced and eg1v1.is1v1(&g.battle)) {
            if (n_act < active_idx.len) {
                active_idx[n_act] = i;
                n_act += 1;
            }
        }
    }
    if (n_act == 0) return 0;

    const SolveJob = struct {
        env: *Env,
        idxs: []const usize,
        node_ids: [*]const i32,
        sides: [*]const u8,
        seeds: [*]const u64,
        budget: u32,
        out_solved: [*]u8,
        out_vals: [*]f32,
        out_pol: [*]f32,
        out_q: [*]f32,
        fn runJob(j: *@This()) void {
            var solver = eg1v1.Solver{};
            for (j.idxs) |i| {
                const g = &j.env.tree[@intCast(j.node_ids[i])];
                const side: usize = @min(@as(usize, j.sides[i]), 1);
                const pl = &g.players[side];
                const sol = solver.solveRoot(&g.battle, g.result, j.budget, j.seeds[i]);
                const n_c = if (side == 0) sol.n1 else sol.n2;
                if (n_c == 0) continue;
                const p_arr = if (side == 0) &sol.p1 else &sol.p2;
                const q_arr = if (side == 0) &sol.q1 else &sol.q2;
                const c_arr = if (side == 0) &sol.c1 else &sol.c2;
                var p_sum: f32 = 0.0;
                for (0..SLOTS) |s| {
                    const ci = pl.slot_choice[s];
                    if (ci == NONE) continue;
                    const want = pl.choices[ci];
                    for (0..n_c) |k| {
                        if (c_arr[k].type == want.type and c_arr[k].data == want.data) {
                            j.out_pol[i * SLOTS + s] = p_arr[k];
                            j.out_q[i * SLOTS + s] = q_arr[k];
                            p_sum += p_arr[k];
                            break;
                        }
                    }
                }
                if (p_sum > 1e-6) {
                    for (0..SLOTS) |s| j.out_pol[i * SLOTS + s] /= p_sum;
                    j.out_vals[i] = if (side == 0) sol.val else (1.0 - sol.val);
                    j.out_solved[i] = 1;
                }
            }
        }
    };

    const n_thr = @min(@min(env.threads, 8), n_act);
    var sjobs: [8]SolveJob = undefined;
    for (0..n_thr) |t| {
        const lo = n_act * t / n_thr;
        const hi = n_act * (t + 1) / n_thr;
        sjobs[t] = .{
            .env = env,
            .idxs = active_idx[lo..hi],
            .node_ids = node_ids,
            .sides = sides,
            .seeds = seeds,
            .budget = node_budget,
            .out_solved = out_solved,
            .out_vals = out_vals,
            .out_pol = out_pol,
            .out_q = out_q,
        };
    }
    const Dispatch = struct {
        fn call(raw: *anyopaque, k: usize) void {
            const arr: *[8]SolveJob = @ptrCast(@alignCast(raw));
            SolveJob.runJob(&arr[k]);
        }
    };
    if (n_thr <= 1) {
        SolveJob.runJob(&sjobs[0]);
    } else {
        env.worker_pool.dispatch(n_thr, Dispatch.call, @ptrCast(&sjobs));
    }
    return @intCast(n_act);
}

// ---------------------------------------------------------------- parallel stepping

const Job = struct { env: *Env, actions: ?[*]const u8, resign: ?[*]const i8 = null, bufs: *const Buffers, lo: usize, hi: usize, tid: usize = 0, stats: Stats = .{}, err: ?anyerror = null };

fn run(env: *Env, actions: ?[*]const u8, resign: ?[*]const i8, bufs: *const Buffers) i32 {
    const n = env.games.len;
    const t = env.threads;
    var jobs: [64]Job = undefined;
    const used = @min(@min(t, jobs.len), env.worker_pool.n_workers + 1);
    for (0..used) |k| jobs[k] = .{ .env = env, .actions = actions, .resign = resign, .bufs = bufs, .lo = n * k / used, .hi = n * (k + 1) / used, .tid = k };
    const Dispatch = struct {
        fn call(raw: *anyopaque, k: usize) void {
            const arr: *[64]Job = @ptrCast(@alignCast(raw));
            work(&arr[k]);
        }
    };
    env.worker_pool.dispatch(used, Dispatch.call, @ptrCast(&jobs));
    var code: i32 = 0;
    for (jobs[0..used]) |*j| {
        inline for (@typeInfo(Stats).@"struct".fields) |f| @field(env.stats, f.name) += @field(j.stats, f.name);
        if (j.err) |e| {
            fail("pkrl: {s}", .{@errorName(e)});
            code = -1;
        }
    }
    return code;
}

fn work(job: *Job) void {
    for (job.lo..job.hi) |g| {
        // (an error inside one game ends that game, counted, as a tie: it starts again with new teams; the call fails only
        // when even that fails, so that a rare state cannot stop a run of billions of decisions)
        stepGame(job, g) catch {
            job.stats.engine_errors += 1;
            finish(job, &job.env.games[g], g, 0, true) catch |e| {
                job.err = e;
                return;
            };
        };
    }
}

// ---------------------------------------------------------------- one game

fn stepGame(job: *Job, g: usize) !void {
    const env = job.env;
    const game = &env.games[g];
    const bufs = job.bufs;
    bufs.ended[g] = 0;
    bufs.outcome[g] = 0;
    env.step_luck[g] = @splat(0);
    for (0..2) |p| {
        // (a row's flags mean something only on a decision: cleared here, so a row without one carries none from the last step)
        bufs.valid[2 * g + p] = 0;
        bufs.first[2 * g + p] = 0;
        bufs.forced[2 * g + p] = 0;
    }
    const actions = job.actions orelse {
        try startGame(job, game, g);
        return;
    };
    if (job.resign) |resign| {
        const w = resign[g];
        if (w != 0) {
            const outcome: i8 = if (w > 0) 1 else -1;
            try finish(job, game, g, outcome, false);
            return;
        }
    }
    // each player's choice
    var c: [2]pkmn.Choice = undefined;
    for (0..2) |p| {
        const pl = &game.players[p];
        c[p] = if (pl.n_choices > 0) pl.choices[0] else .{};
        if (pl.row and !pl.forced) {
            const a = actions[2 * g + p];
            const idx = if (a < SLOTS) pl.slot_choice[a] else NONE;
            if (idx != NONE) c[p] = pl.choices[idx] else {
                job.stats.invalid_actions += 1;
                for (pl.slot_choice) |s| if (s != NONE) {
                    c[p] = pl.choices[s];
                    break;
                };
            }
        }
    }
    const before = game.battle;
    // Live games must only suppress protocol events when `env.skip_events` is set (never on `tree_compact_f16`).
    const result = if (env.skip_events) blk: {
        var options = pkmn.battle.options(pkmn.protocol.NULL, DurationTicks{ .el = &game.elapsed, .battle = &game.battle, .luck = &env.step_luck[g] }, pkmn.gen1.calc.NULL);
        break :blk game.battle.update(c[0], c[1], &options) catch {
            env.step_luck[g] = @splat(0);
            job.stats.engine_errors += 1;
            try finish(job, game, g, 0, false);
            return;
        };
    } else blk: {
        var writer: pkmn.protocol.Writer = .{ .buffer = &game.log };
        var options = pkmn.battle.options(pkmn.protocol.FixedLog{ .writer = &writer }, DurationTicks{ .el = &game.elapsed, .battle = &game.battle, .luck = &env.step_luck[g] }, pkmn.gen1.calc.NULL);
        const r = game.battle.update(c[0], c[1], &options) catch {
            env.step_luck[g] = @splat(0);
            job.stats.engine_errors += 1;
            try finish(job, game, g, 0, false);
            return;
        };
        game.log_len = @intCast(writer.pos);
        readLog(job, game, writer.buffer[0..writer.pos]);
        break :blk r;
    };
    game.result = result;
    for (0..2) |side| game.public_damage[side] = publicLastDamageFor(env, &before, &game.battle, c[0], c[1], side, game.public_damage[side]);
    game.public_binding = updatePublicBinding(&before, &game.battle, c[0], c[1], game.public_binding);
    updatePublicStatusDrops(env, &before, &game.battle, c[0], c[1], &game.public_brn_drops, &game.public_par_drops);
    game.knowledge = know.Knowledge.merge(game.knowledge, know.Knowledge.afterTransition(&before, &game.battle, c[0], c[1]));
    recordPublicHistory(&before, &game.battle, c[0], c[1], game);
    if (result.type != .None) {
        const outcome: i8 = switch (result.type) {
            .Win => 1,
            .Lose => -1,
            else => 0,
        };
        try finish(job, game, g, outcome, false);
        return;
    }
    if (game.battle.turn -| game.start_turn > env.max_turns) {
        try finish(job, game, g, 0, true);
        return;
    }
    const last = [2]rnative.Act{ rnative.actOf(&before, &game.battle, 0, c[0]), rnative.actOf(&before, &game.battle, 1, c[1]) };
    const sent = [2]rnative.Option{ rnative.optionOf(&before, 0, c[0]), rnative.optionOf(&before, 1, c[1]) };
    try observeBoth(job, game, g, last, sent);
    // v6.5: record reachable mid/endgame snapshots into this thread's lock-free ring buffer (after observeBoth so pl.parent/last/sent are synced)
    if (env.scenario_frac > 0 and !env.paired and job.tid < env.snap_shards.len) {
        const a0 = eg1v1.aliveCount(&game.battle.sides[0]);
        const a1 = eg1v1.aliveCount(&game.battle.sides[1]);
        if (a0 >= 1 and a1 >= 1 and a0 + a1 <= 6 and game.battle.turn >= 6 and game.rng.random().uintLessThan(u32, 16) == 0) {
            const sh = &env.snap_shards[job.tid];
            sh.items[sh.head] = captureSnap(game);
            sh.head = (sh.head + 1) % SNAP_PER_SHARD;
            if (sh.count < SNAP_PER_SHARD) sh.count += 1;
        }
    }
}

fn finish(job: *Job, game: *Game, g: usize, outcome: i8, cut: bool) !void {
    const bufs = job.bufs;
    bufs.ended[g] = 1;
    bufs.outcome[g] = outcome;
    bufs.turn[g] = @intCast(@min(game.battle.turn, 65535));
    job.env.ended_teams[g] = game.team_ids;
    job.env.ended_probs[g] = game.team_probs;
    job.stats.games += 1;
    if (outcome == 1) job.stats.p1_wins += 1;
    if (outcome == 0) job.stats.ties += 1;
    if (cut) job.stats.cut_off += 1;
    try startGame(job, game, g);
}

const TeamPick = struct {
    mons: []const pkmn.gen1.helpers.Pokemon,
    id: i32,
    prob: f32,
};

fn pickTeam(env: *const Env, r: std.Random) TeamPick {
    if (env.team_cdf.len == env.total_teams and env.total_teams > 0) {
        const u = r.float(f64);
        var lo: usize = 0;
        var hi: usize = env.team_cdf.len - 1;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (u < env.team_cdf[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const idx = lo;
        var k: usize = env.n_pools - 1;
        for (0..env.n_pools) |i| {
            const start: usize = @intCast(env.pool_offsets[i]);
            if (idx >= start and idx < start + env.pools[i].len) {
                k = i;
                break;
            }
        }
        const local = idx - @as(usize, @intCast(env.pool_offsets[k]));
        return .{
            .mons = env.pools[k][local].mons,
            .id = @intCast(idx),
            .prob = env.team_probs[idx],
        };
    }
    const u = r.float(f32);
    var k: usize = env.n_pools - 1;
    for (0..env.n_pools) |i| {
        if (u < env.pool_cdf[i]) {
            k = i;
            break;
        }
    }
    const pool = env.pools[k];
    const local = r.uintLessThan(usize, pool.len);
    return .{
        .mons = pool[local].mons,
        .id = @intCast(env.pool_offsets[k] + @as(u32, @intCast(local))),
        .prob = env.pool_shares[k] / @as(f32, @floatFromInt(pool.len)),
    };
}

fn startGame(job: *Job, game: *Game, g: usize) !void {
    const env = job.env;
    const r = game.rng.random();
    if (!env.paired and env.scenario_frac > 0 and job.tid < env.snap_shards.len) {
        const sh = &env.snap_shards[job.tid];
        if (sh.count >= 16 and r.float(f32) < env.scenario_frac) {
            const snap = sh.items[r.uintLessThan(usize, sh.count)];
            env.starts[g] +%= 1;
            game.battle = snap.battle;
            game.battle.rng = pkmn.gen1.PRNG.init(r.int(u64));
            game.result = snap.result;
            game.knowledge = snap.knowledge;
            game.elapsed = snap.elapsed;
            game.public_damage = snap.public_damage;
            game.public_binding = snap.public_binding;
            game.public_brn_drops = snap.public_brn_drops;
            game.public_par_drops = snap.public_par_drops;
            game.start_turn = game.battle.turn;
            game.turn_offset = if (!env.paired and env.turn_offset_frac > 0 and r.float(f32) < env.turn_offset_frac) 500 + r.uintLessThan(u16, 350) else 0;
            game.turns_since_progress = snap.turns_since_progress;
            game.hist = snap.hist;
            game.hist_len = snap.hist_len;
            game.team_ids = .{ -1, -1 };
            game.team_probs = .{ 0.0, 0.0 };
            restoreSnapPlayers(game, &snap);
            for (0..2) |p| try observePlayer(job, game, p, snap.last[p], snap.sent, 2 * g + p, false);
            job.bufs.turn[g] = @intCast(@min(game.battle.turn, 65535));
            return;
        }
    }
    var a = pickTeam(env, r);
    var b = pickTeam(env, r);
    if (env.paired) {
        // the pair's teams from its own stream (pair, start), the same for both of its games
        var pr = std.Random.DefaultPrng.init(env.pair_seed +% @as(u64, g / 2) *% 0x100000001B3 +% @as(u64, env.starts[g]) *% 0xD6E8FEB86659FD93);
        a = pickTeam(env, pr.random());
        b = pickTeam(env, pr.random());
        if (g % 2 == 1) std.mem.swap(TeamPick, &a, &b);
    }
    env.starts[g] +%= 1;
    game.team_ids = .{ a.id, b.id };
    game.team_probs = .{ a.prob, b.prob };
    var a_buf: [6]pkmn.gen1.helpers.Pokemon = undefined;
    var b_buf: [6]pkmn.gen1.helpers.Pokemon = undefined;
    var a_mons: []const pkmn.gen1.helpers.Pokemon = a.mons;
    var b_mons: []const pkmn.gen1.helpers.Pokemon = b.mons;
    if (!env.paired and env.random_lead_frac > 0) {
        if (a.mons.len > 1 and r.float(f32) < env.random_lead_frac) {
            const n = @min(a.mons.len, 6);
            @memcpy(a_buf[0..n], a.mons[0..n]);
            const k = 1 + r.uintLessThan(usize, n - 1);
            if (a_buf[k].species != .None) std.mem.swap(pkmn.gen1.helpers.Pokemon, &a_buf[0], &a_buf[k]);
            a_mons = a_buf[0..n];
        }
        if (b.mons.len > 1 and r.float(f32) < env.random_lead_frac) {
            const n = @min(b.mons.len, 6);
            @memcpy(b_buf[0..n], b.mons[0..n]);
            const k = 1 + r.uintLessThan(usize, n - 1);
            if (b_buf[k].species != .None) std.mem.swap(pkmn.gen1.helpers.Pokemon, &b_buf[0], &b_buf[k]);
            b_mons = b_buf[0..n];
        }
    }
    game.battle = pkmn.gen1.helpers.Battle.init(r.int(u64), a_mons, b_mons);
    game.players = .{ .{}, .{} };
    game.turn_offset = if (!env.paired and env.turn_offset_frac > 0 and r.float(f32) < env.turn_offset_frac) 500 + r.uintLessThan(u16, 350) else 0;
    game.turns_since_progress = 0;
    game.hist = std.mem.zeroes([2][V12_HIST][V12_HIST_DIM]f32);
    game.hist_len = 0;
    if (env.skip_events) {
        var options = pkmn.battle.options(pkmn.protocol.NULL, pkmn.gen1.chance.NULL, pkmn.gen1.calc.NULL);
        game.result = try game.battle.update(.{}, .{}, &options);
        game.knowledge = know.initial(&game.battle);
        game.elapsed = .{};
        game.public_damage = .{ 0, 0 };
        game.public_binding = .{ 0, 0 };
        game.public_brn_drops = .{ 0, 0 };
        game.public_par_drops = .{ 0, 0 };
        game.start_turn = 0;
    } else {
        var writer: pkmn.protocol.Writer = .{ .buffer = &game.log };
        var options = pkmn.battle.options(pkmn.protocol.FixedLog{ .writer = &writer }, pkmn.gen1.chance.NULL, pkmn.gen1.calc.NULL);
        game.result = try game.battle.update(.{}, .{}, &options);
        game.knowledge = know.initial(&game.battle);
        game.elapsed = .{};
        game.public_damage = .{ 0, 0 };
        game.public_binding = .{ 0, 0 };
        game.public_brn_drops = .{ 0, 0 };
        game.public_par_drops = .{ 0, 0 };
        game.start_turn = 0;
        game.log_len = @intCast(writer.pos);
        readLog(job, game, writer.buffer[0..writer.pos]);
    }
    try observeBoth(job, game, g, .{ .{}, .{} }, .{ .{}, .{} });
}

/// The update's log, decoded for each player and appended to what it has not read yet (the oldest rows go first when full).
fn readLog(job: *Job, game: *Game, log: []const u8) void {
    for (0..2) |p| {
        const pl = &game.players[p];
        var rows: [MAX_EVENTS]events.Row = undefined;
        var n: usize = 0;
        const dropped = events.decode(log, &game.battle, p, &rows, &n) catch {
            job.stats.decode_errors += 1;
            continue;
        };
        job.stats.dropped_events += dropped;
        for (rows[0..n]) |row| {
            if (pl.n_pending == MAX_EVENTS) {
                std.mem.copyForwards(events.Row, pl.pending[0 .. MAX_EVENTS - 1], pl.pending[1..MAX_EVENTS]);
                pl.n_pending -= 1;
                job.stats.dropped_events += 1;
            }
            pl.pending[pl.n_pending] = row;
            pl.n_pending += 1;
        }
    }
}

/// Each player's observation after an update (or a game's start): its native feature node and, at a decision, its row.
fn observeBoth(job: *Job, game: *Game, g: usize, last: [2]rnative.Act, sent: [2]rnative.Option) !void {
    for (0..2) |p| try observePlayer(job, game, p, last, sent, 2 * g + p, false);
    job.bufs.turn[g] = @intCast(@min(game.battle.turn, 65535));
}

/// Player p's observation: its node, and at a decision its row r of job.bufs (with the privileged labels).
fn observePlayer(job: *Job, game: *Game, p: usize, last: [2]rnative.Act, sent: [2]rnative.Option, r: usize, skip_dmg: bool) !void {
    const env = job.env;
    const bufs = job.bufs;
    const pl = &game.players[p];
    pl.row = false;
    pl.forced = false;
    pl.slot_choice = @splat(NONE);
    const request = if (p == 0) game.result.p1 else game.result.p2;
    pl.n_choices = game.battle.choices(if (p == 0) .P1 else .P2, request, &pl.choices);
    // a free node slot: neither the latest node nor the last decision node (the next node reads both)
    var slot: u8 = 0;
    while (slot == pl.current or slot == pl.anchor) slot += 1;
    const node = &pl.nodes[slot];
    rnative.snapInto(&node.snap, env.tables, &game.battle, game.result, game.knowledge, p, last);
    node.snap.last_damage = game.public_damage[p];
    setPvBinding(&node.snap.opp_pv, game.public_binding[1 - p] > 0);
    node.snap.opp_brn_drops = game.public_brn_drops[1 - p];
    node.snap.opp_par_drops = game.public_par_drops[1 - p];
    node.snap.has_opp_status_drops = true;
    const parent: ?*const rnative.Node = if (pl.current == NONE) null else &pl.nodes[pl.current];
    pl.parent = pl.current;
    pl.sent = sent[p];
    pl.last = last;
    var slots: [pkmn.CHOICES_SIZE]f32 = undefined;
    var input: rmodel.Input = .{};
    var damage: [DAMAGE_W]f32 = @splat(0);
    const decision = if (skip_dmg)
        try rnative.observe(env.tables, parent, sent[p], &node.snap, node, &slots, &input)
    else
        try rnative.observeDamage(env.tables, parent, sent[p], &node.snap, node, &slots, &input, &damage);
    input.field[28] = publicTrapProb(game.public_binding[1 - p]);
    pl.current = slot;
    if (!decision) return;
    pl.anchor = slot;
    var mapped: usize = 0;
    const legal = bufs.legal[r * SLOTS ..][0..SLOTS];
    @memset(legal, 0);
    for (0..node.snap.n_legal) |i| {
        if (slots[i] < 0) continue;
        const s: usize = @intFromFloat(slots[i]);
        if (s >= SLOTS or pl.slot_choice[s] != NONE) continue;
        pl.slot_choice[s] = @intCast(i);
        legal[s] = 1;
        mapped += 1;
    }
    pl.choices = node.snap.choices; // (the snapshot's legal options, in the order its slots refer to)
    pl.n_choices = node.snap.n_legal;
    pl.forced = mapped <= 1 or node.snap.n_legal == 1;
    if (mapped == 0) {
        pl.slot_choice[0] = 0;
        legal[0] = 1;
    }
    pl.row = true;
    bufs.valid[r] = 1;
    bufs.forced[r] = @intFromBool(pl.forced);
    bufs.first[r] = @intFromBool(pl.first);
    pl.first = false;
    const extra = extraFeatures(env, env.tables, &game.battle, &game.knowledge, &game.elapsed, game.public_binding[1 - p], game.public_par_drops[1 - p], game.turn_offset, p, &input);
    const v12 = v12Features(env.tables, &game.battle, &game.knowledge, game.turns_since_progress, &game.hist[p], game.hist_len, p, &input);
    if (skip_dmg and env.tree_compact_f16) {
        const f16_ptr: [*]f16 = @ptrCast(@alignCast(bufs.floats));
        flattenCompactF16(&input, &extra, &v12, bufs.ids[r * IDS ..][0..IDS], f16_ptr[r * COMPACT_FLOATS ..][0..COMPACT_FLOATS]);
    } else {
        flatten(&input, &damage, &extra, &v12, bufs.ids[r * IDS ..][0..IDS], bufs.floats[r * FLOATS ..][0..FLOATS]);
    }
    if (env.skip_events or (skip_dmg and env.tree_compact_f16)) {
        bufs.n_events[r] = 0;
        pl.n_pending = 0;
    } else {
        const ev = bufs.events[r * MAX_EVENTS * events.FIELDS ..][0 .. MAX_EVENTS * events.FIELDS];
        @memset(ev, 0);
        for (pl.pending[0..pl.n_pending], 0..) |row, k| @memcpy(ev[k * events.FIELDS ..][0..events.FIELDS], &row);
        bufs.n_events[r] = @intCast(pl.n_pending);
        pl.n_pending = 0;
    }
    if (!skip_dmg) {
        writePrivate(env, game, p, bufs.priv_ids[r * PRIV_IDS ..][0..PRIV_IDS], bufs.priv_floats[r * PRIV_FLOATS ..][0..PRIV_FLOATS]);
    }
    job.stats.decisions += 1;
}

/// The opponent's true team for player p (labels and the privileged critic's input; never the policy's input).
fn writePrivate(env: *Env, game: *const Game, p: usize, ids: []i16, floats: []f32) void {
    const q = 1 - p;
    const foe = &game.battle.sides[q];
    const active: usize = if (foe.order[0] > 0) foe.order[0] - 1 else 6;
    @memset(ids, 0);
    @memset(floats, 0);
    for (0..6) |k| {
        const mon = &foe.pokemon[k];
        if (mon.species == .None) continue;
        ids[k * 6] = @intCast(env.tables.species_id[@intFromEnum(mon.species)]);
        for (mon.moves, 0..) |m, j| {
            if (m.id != .None) ids[k * 6 + 1 + j] = @intCast(env.tables.move_id[@intFromEnum(m.id)]);
        }
        ids[k * 6 + 5] = events.statusCategory(mon.status);
        floats[k * 3] = if (mon.stats.hp > 0) @as(f32, @floatFromInt(mon.hp)) / @as(f32, @floatFromInt(mon.stats.hp)) else 0;
        floats[k * 3 + 1] = if (game.knowledge.seen[q][k]) 1 else 0;
        floats[k * 3 + 2] = if (k == active) 1 else 0;
    }
}

// ---------------------------------------------------------------- determinization (ExIt phase 1)

const ENGINE_BOOSTS = [_][2]u16{ .{ 25, 100 }, .{ 28, 100 }, .{ 33, 100 }, .{ 40, 100 }, .{ 50, 100 }, .{ 66, 100 }, .{ 1, 1 }, .{ 15, 10 }, .{ 2, 1 }, .{ 25, 10 }, .{ 3, 1 }, .{ 35, 10 }, .{ 4, 1 } };

fn boostedStat(stat: u16, boost: i4) u16 {
    const m = ENGINE_BOOSTS[@as(usize, @intCast(@as(i8, boost) + 6))];
    return @intCast(@max(1, @min(999, @as(u32, stat) * m[0] / m[1])));
}

fn knownMove(m: pkmn.gen1.Move, known: []const pkmn.gen1.Move) bool {
    if (m == .None) return false;
    for (known) |km| if (km == m) return true;
    return false;
}

fn hasAll(moves: []const pkmn.gen1.Move, known: []const pkmn.gen1.Move) bool {
    for (known) |km| {
        if (km == .None) continue;
        if (std.mem.indexOfScalar(pkmn.gen1.Move, moves, km) == null) return false;
    }
    return true;
}

/// An HP value with the same public percentage under `max` (uniform among them), 0 for 0.
fn sameBucketHp(r: std.Random, pct: u8, max: u16) u16 {
    if (pct == 0 or max == 0) return 0;
    var lo: u16 = 0;
    var hi: u16 = 0;
    var h: u16 = 1;
    while (h <= max) : (h += 1) {
        if (events.publicPct(h, max) == pct) {
            if (lo == 0) lo = h;
            hi = h;
        } else if (lo != 0) break;
    }
    if (lo == 0) return @max(1, @as(u16, @intCast(@as(u32, max) * pct / 100)));
    return lo + r.uintLessThan(u16, hi - lo + 1);
}

const TEAM_PROBES = 256;

/// Whether `team` holds every Pokemon of `side` that player 1 - q has seen, with all of its seen moves.
fn teamFits(team: []const pkmn.gen1.helpers.Pokemon, side: anytype, k: *const know.Knowledge, q: usize) bool {
    for (0..6) |s| {
        const mon = &side.pokemon[s];
        if (mon.species == .None or !k.seen[q][s]) continue;
        var ok = false;
        for (team) |cand| if (cand.species == mon.species and hasAll(cand.moves, k.moves[q][s][0..])) {
            ok = true;
        };
        if (!ok) return false;
    }
    return true;
}

/// A seen Pokemon's unseen moves, stats and exact HP (within the same public percentage) from pool set `set`.
fn applySet(mon: anytype, set: pkmn.gen1.helpers.Pokemon, known: []const pkmn.gen1.Move, r: std.Random, fallbacks: *u32) void {
    const fresh = pkmn.gen1.helpers.Pokemon.init(set);
    var extra: [4]pkmn.gen1.Move = undefined;
    var ne: usize = 0;
    for (set.moves) |m| if (!knownMove(m, known) and ne < 4) {
        extra[ne] = m;
        ne += 1;
    };
    var ei: usize = 0;
    var short = false;
    for (&mon.moves) |*ms| {
        if (knownMove(ms.id, known)) continue;
        if (ei < ne) {
            ms.* = .{ .id = extra[ei], .pp = @intCast(@min(pkmn.gen1.Move.pp(extra[ei]) / 5 * 8, 61)) };
            ei += 1;
        } else if (ms.id != .None) short = true; // (the set has fewer moves: this slot's move is kept)
    }
    if (short) fallbacks.* += 1;
    const pct = events.publicPct(mon.hp, mon.stats.hp);
    mon.stats = fresh.stats;
    mon.hp = sameBucketHp(r, pct, mon.stats.hp);
}

/// Replaces, in `game` (a copy), what player p cannot know about its opponent with a sample consistent with what p has
/// seen. Whole teams first: a pool team holding every seen Pokemon with all of its seen moves (TEAM_PROBES random tries)
/// gives the seen Pokemon's hidden parts and the unseen Pokemon. Otherwise Pokemon by Pokemon: each unseen Pokemon by a
/// random pool Pokemon of a species not on the side yet (full HP, no status); each seen
/// Pokemon's unseen moves, stats (DVs, stat experience) and exact HP (within the same public percentage) from a random pool
/// set of its species that has every move p has seen (none: its moves and stats are kept; counted in `fallbacks`); the
/// active's battle stats recomputed from its new stats (its boosts, burn, paralysis), its moves mirrored (unless
/// transformed), a Substitute's HP resampled. Then, on both sides, every hidden random duration (sleep, confusion,
/// Thrash, Bide, binding, Disable) resampled from its prior given its public tick count (resampleDurations). Depends on
/// p's knowledge and the public state only.
fn determinize(env: *const Env, game: *Game, p: usize, r: std.Random, fallbacks: *u32) void {
    const q = 1 - p;
    const k = &game.knowledge;
    // (each slot draws from its own stream, seeded first: a fixed seed gives the same sample turn after turn wherever that
    // slot's knowledge is unchanged, whatever the other slots draw: the persistent particles of the search's belief)
    var slot_prng: [6]std.Random.DefaultPrng = undefined;
    for (&slot_prng) |*sp| sp.* = std.Random.DefaultPrng.init(r.int(u64));
    var dur_prng = std.Random.DefaultPrng.init(r.int(u64)); // (the hidden durations' own stream: resampleDurations)
    const side = &game.battle.sides[q];
    const active: usize = if (side.order[0] > 0) side.order[0] - 1 else 6;
    const disabled_move_id: pkmn.gen1.Move = if (active < 6 and side.active.volatiles.disable_move != 0 and side.active.volatiles.disable_move <= 4)
        side.active.moves[side.active.volatiles.disable_move - 1].id
    else
        .None;
    var used: [6]pkmn.gen1.Species = @splat(.None);
    var nu: usize = 0;
    for (0..6) |s| if (side.pokemon[s].species != .None and k.seen[q][s]) {
        used[nu] = side.pokemon[s].species;
        nu += 1;
    };
    // whole teams first: a pool team that holds every seen Pokemon (its species, with all of its seen moves); its other
    // Pokemon fill the unseen slots in a random order (none found in TEAM_PROBES random teams: Pokemon by Pokemon)
    var team_pick: ?[]const pkmn.gen1.helpers.Pokemon = null;
    var probes: usize = 0;
    while (env.team_det and probes < TEAM_PROBES) : (probes += 1) {
        const team = pickTeam(env, r).mons;
        if (teamFits(team, side, k, q)) {
            team_pick = team;
            break;
        }
    }
    var rest: [6]pkmn.gen1.helpers.Pokemon = undefined;
    var n_rest: usize = 0;
    if (team_pick) |team| {
        for (team) |cand| if (std.mem.indexOfScalar(pkmn.gen1.Species, used[0..nu], cand.species) == null) {
            rest[n_rest] = cand;
            n_rest += 1;
        };
        r.shuffle(pkmn.gen1.helpers.Pokemon, rest[0..n_rest]);
    }
    var rest_i: usize = 0;
    for (0..6) |s| {
        const mon = &side.pokemon[s];
        if (mon.species == .None) continue;
        const rs = slot_prng[s].random();
        if (!k.seen[q][s] and rest_i < n_rest) {
            mon.* = pkmn.gen1.helpers.Pokemon.init(rest[rest_i]);
            used[nu] = rest[rest_i].species;
            nu += 1;
            rest_i += 1;
            continue;
        }
        if (!k.seen[q][s]) {
            var tries: usize = 0;
            while (tries < 64) : (tries += 1) {
                const team = pickTeam(env, rs).mons;
                const cand = team[rs.uintLessThan(usize, team.len)];
                if (std.mem.indexOfScalar(pkmn.gen1.Species, used[0..nu], cand.species) != null) continue;
                mon.* = pkmn.gen1.helpers.Pokemon.init(cand);
                used[nu] = cand.species;
                nu += 1;
                break;
            }
            continue;
        }
        const known = k.moves[q][s][0..];
        var pick: ?pkmn.gen1.helpers.Pokemon = null;
        if (team_pick) |team| {
            for (team) |cand| if (cand.species == mon.species) {
                pick = cand;
            };
        }
        if (pick == null) {
            // a uniform pick among the species' pool sets with every seen move: rejection sampling first (exact: the
            // first fitting draw of uniform proposals is uniform among the fitting sets), the full scan when it fails
            const list = env.by_species[@intFromEnum(mon.species)];
            var tries: usize = 0;
            while (list.len > 0 and tries < 64) : (tries += 1) {
                const cand = list[rs.uintLessThan(usize, list.len)];
                if (hasAll(cand.moves, known)) {
                    pick = cand;
                    break;
                }
            }
            if (pick == null) {
                var count: usize = 0;
                for (list) |cand| {
                    if (!hasAll(cand.moves, known)) continue;
                    count += 1;
                    if (rs.uintLessThan(usize, count) == 0) pick = cand;
                }
            }
        }
        // Detect any publicly known Mimic-copied slot BEFORE applySet overwrites unrevealed slots of mon.moves
        // (checking after applySet would leak a true unrevealed move if the sampled set happened to contain .Mimic).
        var mimic_slot: ?usize = null;
        var mimic_mv: pkmn.gen1.MoveSlot = undefined;
        if (s == active and !side.active.volatiles.Transform and knownMove(.Mimic, known)) {
            for (side.active.moves, 0..) |amv, j| {
                if (amv.id != .None and amv.id != mon.moves[j].id and mon.moves[j].id == .Mimic) {
                    mimic_slot = j;
                    mimic_mv = amv;
                    break;
                }
            }
        }
        if (pick) |set| applySet(mon, set, known, rs, fallbacks) else fallbacks.* += 1;
        if (s == active) {
            const a = &side.active;
            if (!a.volatiles.Transform) {
                a.moves = mon.moves;
                if (mimic_slot) |ms| a.moves[ms] = mimic_mv;
                a.stats.hp = mon.stats.hp;
                a.stats.atk = boostedStat(mon.stats.atk, a.boosts.atk);
                a.stats.def = boostedStat(mon.stats.def, a.boosts.def);
                a.stats.spe = boostedStat(mon.stats.spe, a.boosts.spe);
                a.stats.spc = boostedStat(mon.stats.spc, a.boosts.spc);
                var bd: u8 = 0;
                while (bd < game.public_brn_drops[q]) : (bd += 1) a.stats.atk = @max(1, a.stats.atk / 2);
                var pd: u8 = 0;
                while (pd < game.public_par_drops[q]) : (pd += 1) a.stats.spe = @max(1, a.stats.spe / 4);
            }
            if (a.volatiles.Substitute) a.volatiles.substitute = 1 + rs.uintLessThan(u8, @as(u8, @intCast(@max(1, @min(255, mon.stats.hp / 4)))));
            if (a.volatiles.Bide) a.volatiles.state = 0;
            if (disabled_move_id != .None) {
                var at: ?usize = null;
                for (a.moves, 0..) |m, j| if (m.id == disabled_move_id) {
                    at = j;
                };
                if (at == null) {
                    var j: usize = 4;
                    while (j > 0) {
                        j -= 1;
                        if (!knownMove(a.moves[j].id, known)) break;
                    }
                    var used_n: u8 = 0;
                    for (k.moves[q][s], k.used[q][s]) |km, cnt| if (km == disabled_move_id) {
                        used_n = cnt;
                    };
                    const mx: u16 = @min(@as(u16, pkmn.gen1.Move.pp(disabled_move_id)) / 5 * 8, 61);
                    a.moves[j] = .{ .id = disabled_move_id, .pp = @intCast(mx -| used_n) };
                    if (!a.volatiles.Transform) mon.moves[j] = a.moves[j];
                    at = j;
                }
                a.volatiles.disable_move = @intCast(at.? + 1);
            }
        }
    }
    const av = side.active.volatiles;
    if (!(av.Thrashing or av.Rage or av.Charging or av.Binding or av.Bide)) side.last_selected_move = side.last_used_move;
    var last_idx: u8 = 0;
    if (side.last_selected_move != .None and side.last_selected_move != .SKIP_TURN) {
        for (side.active.moves, 0..) |m, j| {
            if (m.id == side.last_selected_move) {
                last_idx = @intCast(j + 1);
                break;
            }
        }
    }
    var counterable: u8 = 0;
    if (side.last_used_move != .None and side.last_used_move != .SKIP_TURN) {
        const info = pkmn.gen1.Move.get(side.last_used_move);
        counterable = @intFromBool(side.last_used_move != .Counter and info.bp > 0 and (info.type == .Normal or info.type == .Fighting));
    }
    game.battle.last_moves[q] = .{ .index = @intCast(last_idx), .counterable = @intCast(counterable) };
    game.battle.last_damage = game.public_damage[p];
    game.public_damage[q] = game.public_damage[p];
    game.battle.rng = @TypeOf(game.battle.rng).init(dur_prng.random().int(u64));
    resampleDurations(game, dur_prng.random());
}

/// Determinizes side `q` of `game` strictly conditioned on what `1 - q` has publicly seen (`k.seen[q]`,
/// `k.moves[q]`), filling unseen bench Pokemon and unseen moves of seen Pokemon from belief-model samples
/// `(spec_sp[6], spec_mv[6][4])` (rmodel IDs; falls back to pool sets if a species/move is missing).
/// Never reads private information of side `q` beyond public HP%, status, boosts, volatiles, and `k`.
fn determinizeSideBelief(
    env: *const Env,
    game: *Game,
    q: usize,
    r: std.Random,
    spec_sp: [*]const u16,
    spec_mv: [*]const u16,
    fallbacks: *u32,
) void {
    const k = &game.knowledge;
    var slot_prng: [6]std.Random.DefaultPrng = undefined;
    for (&slot_prng) |*sp| sp.* = std.Random.DefaultPrng.init(r.int(u64));
    const side = &game.battle.sides[q];
    const active: usize = if (side.order[0] > 0) side.order[0] - 1 else 6;
    const disabled_move_id: pkmn.gen1.Move = if (active < 6 and side.active.volatiles.disable_move != 0 and side.active.volatiles.disable_move <= 4)
        side.active.moves[side.active.volatiles.disable_move - 1].id
    else
        .None;

    var used: [6]pkmn.gen1.Species = @splat(.None);
    var nu: usize = 0;
    for (0..6) |s| if (side.pokemon[s].species != .None and k.seen[q][s]) {
        used[nu] = side.pokemon[s].species;
        nu += 1;
    };

    // Decode belief-sampled team entries into engine enums
    const BeliefMon = struct {
        sp: pkmn.gen1.Species = .None,
        moves: [4]pkmn.gen1.Move = @splat(.None),
        nm: usize = 0,
    };
    var bmons: [6]BeliefMon = @splat(.{});
    var nb: usize = 0;
    for (0..6) |j| {
        const rid_sp = spec_sp[j];
        if (rid_sp == 0 or rid_sp >= env.id_to_species.len) continue;
        const esp = env.id_to_species[rid_sp];
        if (esp == .None) continue;
        var bm = BeliefMon{ .sp = esp };
        for (0..4) |mj| {
            const rid_mv = spec_mv[j * 4 + mj];
            if (rid_mv == 0 or rid_mv >= env.id_to_move.len) continue;
            const emv = env.id_to_move[rid_mv];
            if (emv == .None or emv == .SKIP_TURN) continue;
            if (std.mem.indexOfScalar(pkmn.gen1.Move, bm.moves[0..bm.nm], emv) != null) continue;
            bm.moves[bm.nm] = emv;
            bm.nm += 1;
        }
        bmons[nb] = bm;
        nb += 1;
    }

    // Collect unseen belief species (deduplicated against `used` and against each other) & shuffle order
    var unseen: [6]BeliefMon = undefined;
    var n_unseen: usize = 0;
    for (bmons[0..nb]) |bm| {
        if (bm.nm == 0) continue;
        if (std.mem.indexOfScalar(pkmn.gen1.Species, used[0..nu], bm.sp) != null) continue;
        var dup = false;
        for (unseen[0..n_unseen]) |u| if (u.sp == bm.sp) {
            dup = true;
        };
        if (dup) continue;
        unseen[n_unseen] = bm;
        n_unseen += 1;
    }
    if (n_unseen > 1) r.shuffle(BeliefMon, unseen[0..n_unseen]);

    var unseen_i: usize = 0;
    for (0..6) |s| {
        const mon = &side.pokemon[s];
        if (mon.species == .None) continue;
        const rs = slot_prng[s].random();

        // Unseen bench Pokemon: replace completely with belief-sampled mon (or pool fallback)
        if (!k.seen[q][s]) {
            if (unseen_i < n_unseen) {
                const cand = unseen[unseen_i];
                unseen_i += 1;
                mon.* = pkmn.gen1.helpers.Pokemon.init(.{ .species = cand.sp, .moves = cand.moves[0..cand.nm], .level = 100 });
                used[nu] = cand.sp;
                nu += 1;
                continue;
            }
            var tries: usize = 0;
            while (tries < 64) : (tries += 1) {
                const team = pickTeam(env, rs).mons;
                const cand = team[rs.uintLessThan(usize, team.len)];
                if (std.mem.indexOfScalar(pkmn.gen1.Species, used[0..nu], cand.species) != null) continue;
                mon.* = pkmn.gen1.helpers.Pokemon.init(cand);
                used[nu] = cand.species;
                nu += 1;
                break;
            }
            continue;
        }

        // Seen Pokemon: preserve known moves & exact revealed PP, replace hidden moves/stats/bucket HP
        const known = k.moves[q][s][0..];
        var matched: ?BeliefMon = null;
        for (bmons[0..nb]) |bm| if (bm.sp == mon.species and bm.nm > 0) {
            matched = bm;
            break;
        };
        // Count how many non-known moves we need to fill without leaking any true hidden move
        var n_known_on_mon: usize = 0;
        var n_total_slots: usize = 0;
        for (mon.moves) |ms| {
            if (ms.id != .None) n_total_slots += 1;
            if (knownMove(ms.id, known)) n_known_on_mon += 1;
        }
        var extra_buf: [4]pkmn.gen1.Move = @splat(.None);
        var ne: usize = 0;
        if (matched) |bm| {
            for (bm.moves[0..bm.nm]) |mv| {
                if (!knownMove(mv, known) and std.mem.indexOfScalar(pkmn.gen1.Move, extra_buf[0..ne], mv) == null and ne < 4) {
                    extra_buf[ne] = mv;
                    ne += 1;
                }
            }
        }
        // Top up from matching pool set if belief entry was absent or short on distinct moves
        if (ne + n_known_on_mon < n_total_slots) {
            const list = env.by_species[@intFromEnum(mon.species)];
            var pick: ?pkmn.gen1.helpers.Pokemon = null;
            var tries: usize = 0;
            while (list.len > 0 and tries < 64) : (tries += 1) {
                const cand = list[rs.uintLessThan(usize, list.len)];
                if (hasAll(cand.moves, known)) {
                    pick = cand;
                    break;
                }
            }
            if (pick == null) {
                var count: usize = 0;
                for (list) |cand| {
                    if (!hasAll(cand.moves, known)) continue;
                    count += 1;
                    if (rs.uintLessThan(usize, count) == 0) pick = cand;
                }
            }
            if (pick) |pset| {
                for (pset.moves) |mv| {
                    if (!knownMove(mv, known) and std.mem.indexOfScalar(pkmn.gen1.Move, extra_buf[0..ne], mv) == null and ne < 4) {
                        extra_buf[ne] = mv;
                        ne += 1;
                    }
                }
            }
        }
        // Build combined moves slice [known..., extra...] and apply standard L100 stats + sameBucketHp
        var all_mvs: [4]pkmn.gen1.Move = @splat(.None);
        var n_all: usize = 0;
        for (known) |km| if (km != .None and n_all < 4) {
            all_mvs[n_all] = km;
            n_all += 1;
        };
        for (extra_buf[0..ne]) |em| if (n_all < 4) {
            all_mvs[n_all] = em;
            n_all += 1;
        };
        // Detect any publicly known Mimic-copied slot BEFORE applySet overwrites unrevealed slots of mon.moves.
        var mimic_slot: ?usize = null;
        var mimic_mv: pkmn.gen1.MoveSlot = undefined;
        if (s == active and !side.active.volatiles.Transform and knownMove(.Mimic, known)) {
            for (side.active.moves, 0..) |amv, j| {
                if (amv.id != .None and amv.id != mon.moves[j].id and mon.moves[j].id == .Mimic) {
                    mimic_slot = j;
                    mimic_mv = amv;
                    break;
                }
            }
        }
        if (n_all > 0) {
            const set = pkmn.gen1.helpers.Pokemon{ .species = mon.species, .moves = all_mvs[0..n_all], .level = mon.level };
            applySet(mon, set, known, rs, fallbacks);
        } else {
            fallbacks.* += 1;
        }

        if (s == active) {
            const a = &side.active;
            if (!a.volatiles.Transform) {
                a.moves = mon.moves;
                if (mimic_slot) |ms| a.moves[ms] = mimic_mv;
                a.stats.hp = mon.stats.hp;
                a.stats.atk = boostedStat(mon.stats.atk, a.boosts.atk);
                a.stats.def = boostedStat(mon.stats.def, a.boosts.def);
                a.stats.spe = boostedStat(mon.stats.spe, a.boosts.spe);
                a.stats.spc = boostedStat(mon.stats.spc, a.boosts.spc);
                var bd: u8 = 0;
                while (bd < game.public_brn_drops[q]) : (bd += 1) a.stats.atk = @max(1, a.stats.atk / 2);
                var pd: u8 = 0;
                while (pd < game.public_par_drops[q]) : (pd += 1) a.stats.spe = @max(1, a.stats.spe / 4);
            }
            if (a.volatiles.Substitute) a.volatiles.substitute = 1 + rs.uintLessThan(u8, @as(u8, @intCast(@max(1, @min(255, mon.stats.hp / 4)))));
            if (a.volatiles.Bide) a.volatiles.state = 0;
            if (disabled_move_id != .None) {
                var at: ?usize = null;
                for (a.moves, 0..) |m, j| if (m.id == disabled_move_id) {
                    at = j;
                };
                if (at == null) {
                    var j: usize = 4;
                    while (j > 0) {
                        j -= 1;
                        if (!knownMove(a.moves[j].id, known)) break;
                    }
                    var used_n: u8 = 0;
                    for (k.moves[q][s], k.used[q][s]) |km, cnt| if (km == disabled_move_id) {
                        used_n = cnt;
                    };
                    const mx: u16 = @min(@as(u16, pkmn.gen1.Move.pp(disabled_move_id)) / 5 * 8, 61);
                    a.moves[j] = .{ .id = disabled_move_id, .pp = @intCast(mx -| used_n) };
                    if (!a.volatiles.Transform) mon.moves[j] = a.moves[j];
                    at = j;
                }
                a.volatiles.disable_move = @intCast(at.? + 1);
            }
        }
    }

    const av = side.active.volatiles;
    if (!(av.Thrashing or av.Rage or av.Charging or av.Binding or av.Bide)) side.last_selected_move = side.last_used_move;
    var last_idx: u8 = 0;
    if (side.last_selected_move != .None and side.last_selected_move != .SKIP_TURN) {
        for (side.active.moves, 0..) |m, j| {
            if (m.id == side.last_selected_move) {
                last_idx = @intCast(j + 1);
                break;
            }
        }
    }
    var counterable: u8 = 0;
    if (side.last_used_move != .None and side.last_used_move != .SKIP_TURN) {
        const info = pkmn.gen1.Move.get(side.last_used_move);
        counterable = @intFromBool(side.last_used_move != .Counter and info.bp > 0 and (info.type == .Normal or info.type == .Fighting));
    }
    game.battle.last_moves[q] = .{ .index = @intCast(last_idx), .counterable = @intCast(counterable) };
}

/// Every hidden random duration, on BOTH sides (a player sees neither its own nor its opponent's remaining sleep,
/// confusion, Thrash, Bide, binding or Disable turns), resampled from the engine's prior (Rolls in gen1/mechanics.zig,
/// Pokemon Showdown mode) conditioned on the public tick count (Elapsed): the initial draw d, then d - k left after k
/// ticks, consistent with the effect still running. Rest's sleep (EXT) is known and kept. Uses public state only (which
/// effects are running and their tick counts), never the true remaining counters.
fn resampleDurations(game: *Game, r: std.Random) void {
    const Status = pkmn.gen1.Status;
    const el = &game.elapsed;
    for (0..2) |s| {
        const side = &game.battle.sides[s];
        for (&side.pokemon, 0..) |*mon, i| {
            if (mon.species == .None or !Status.is(mon.status, .SLP) or Status.is(mon.status, .EXT)) continue;
            mon.status = Status.slp(@intCast(uniformLeft(r, 1, 7, el.sleep[s][i], 1))); // (1-7; wakes at 0)
        }
        const v = &side.active.volatiles;
        if (v.Confusion) v.confusion = @intCast(uniformLeft(r, 2, 5, el.confusion[s], 1)); // (2-5; ends at 0)
        if (v.disable_duration > 0) v.disable_duration = @intCast(uniformLeft(r, 1, 8, el.disable[s], 1)); // (1-8)
        if (v.Thrashing or v.Bide) {
            v.attacks = @intCast(uniformLeft(r, 2, 3, el.attacks[s], 1)); // (2-3; ends at 0)
        } else if (v.Binding) {
            // (cleared at the end of the turn once 0: 0 left only at a mid-turn decision, a fainted Pokemon's replacement)
            const mid_turn = game.battle.sides[0].stored().hp == 0 or game.battle.sides[1].stored().hp == 0;
            v.attacks = @intCast(bindingLeft(r, el.attacks[s], if (mid_turn) 0 else 1));
        }
    }
}

/// The remaining count of a duration drawn uniformly from [lo, hi], after k public ticks, given it has min_left or more
/// left (it is still running): uniform on [max(lo, k + min_left) - k, hi - k]. A history the prior cannot produce (a
/// fixture's edited state) gives min_left.
fn uniformLeft(r: std.Random, lo: u8, hi: u8, k: u8, min_left: u8) u8 {
    const a = @max(lo, k +| min_left);
    if (a > hi) return min_left;
    return a + r.uintLessThan(u8, hi - a + 1) - k;
}

/// Binding moves: n in {2, 2, 2, 3, 3, 3, 4, 5} (Rolls.distribution), stored as n - 1 and decremented each later turn.
/// After k ticks, n - 1 - k >= min_left, n drawn with those weights (min_left when the history is impossible).
fn bindingLeft(r: std.Random, k: u8, min_left: u8) u8 {
    const weights = [_]u8{ 3, 3, 1, 1 }; // (n = j + 2: n - 1 - k = j + 1 - k)
    var total: u8 = 0;
    for (weights, 0..) |w, j| total += if (j + 1 >= k + min_left) w else 0;
    if (total == 0) return min_left;
    var x = r.uintLessThan(u8, total);
    for (weights, 0..) |w, j| {
        if (j + 1 < k + min_left) continue;
        if (x < w) return @intCast(j + 1 - k);
        x -= w;
    }
    unreachable;
}

/// The public tick counts, kept as the engine's chance interface sees them (otherwise a no-op, as chance.NULL): every
/// new draw of a duration calls observe(field, holder, ...) (a start, an overwrite, or a clear: Haze, a switch), every
/// tick calls the field's own callback (.continuing, or .ended when it runs out), in the order they happen, so a duration
/// drawn and ticked in the same turn counts that tick. All of these events are in the public log.
const DurationTicks = struct {
    el: *Elapsed,
    battle: *const Battle,
    luck: ?*[LUCK_M_DIM]f32 = null,
    pub const Error = error{};
    /// (the engine's Optional(Observation(field)) tags: its enum literals coerce to this)
    const Obs = enum { None, started, continuing, ended, overwritten, unused1, unused2, unused3, unused4 };

    fn side(player: anytype) usize {
        return @intFromEnum(player);
    }
    fn count(self: DurationTicks, comptime field: anytype, player: anytype) *u8 {
        const s = side(player);
        return switch (field) {
            .sleep => &self.el.sleep[s][self.battle.sides[s].order[0] -| 1],
            .confusion => &self.el.confusion[s],
            .disable => &self.el.disable[s],
            .attacking, .binding => &self.el.attacks[s],
            else => unreachable,
        };
    }
    fn tickOn(self: DurationTicks, comptime field: anytype, player: anytype, obs: Obs) void {
        const k = self.count(field, player);
        switch (obs) {
            .continuing => k.* +|= 1,
            .None => {}, // (Rest's known sleep: not counted; it is not resampled)
            else => k.* = 0, // (ended)
        }
    }

    pub fn observe(self: DurationTicks, comptime field: anytype, player: anytype, obs: Obs) void {
        _ = obs; // (every observe is a new draw or a clear: the count restarts)
        switch (field) {
            .sleep, .confusion, .disable, .attacking, .binding => self.count(field, player).* = 0,
            else => {},
        }
    }
    pub fn sleep(self: DurationTicks, player: anytype, obs: Obs) Error!void {
        if (obs == .None) {
            // Rest sleep (EXT): track public turn count (0 -> 1 on sleep turn 1, 0 on wake) so model distinguishes Rest turn 0 vs 1.
            const s = side(player);
            const k = self.count(.sleep, player);
            if (pkmn.gen1.Status.duration(self.battle.sides[s].stored().status) == 0) {
                k.* = 0;
            } else {
                k.* +|= 1;
            }
            return;
        }
        if (self.luck) |lk| {
            const k = self.count(.sleep, player).*;
            if (k < 7 and (obs == .ended or obs == .continuing)) {
                const p_wake: f32 = 1.0 / @as(f32, @floatFromInt(7 - k));
                const x: f32 = if (obs == .ended) 1.0 else 0.0;
                lk[side(player) * 9 + 7] += x - p_wake;
            }
        }
        self.tickOn(.sleep, player, obs);
    }
    pub fn confusion(self: DurationTicks, player: anytype, obs: Obs) Error!void {
        self.tickOn(.confusion, player, obs);
    }
    pub fn disable(self: DurationTicks, player: anytype, obs: Obs) Error!void {
        self.tickOn(.disable, player, obs);
    }
    pub fn attacking(self: DurationTicks, player: anytype, obs: Obs) Error!void {
        self.tickOn(.attacking, player, obs);
    }
    pub fn binding(self: DurationTicks, player: anytype, obs: Obs) Error!void {
        self.tickOn(.binding, player, obs);
    }

    pub fn commit(_: DurationTicks, _: anytype, _: anytype) Error!void {}
    pub fn glitch(_: DurationTicks) void {}
    pub fn clearPending(_: DurationTicks) void {}
    pub fn switched(_: DurationTicks, _: anytype, _: u8) void {}
    pub fn speedTie(self: DurationTicks, p1: bool) Error!void {
        if (self.luck) |lk| {
            lk[18] += if (p1) 0.5 else -0.5;
        }
    }
    pub fn hit(self: DurationTicks, player: anytype, ok: bool, acc: anytype) Error!void {
        if (self.luck) |lk| {
            const p: f32 = @as(f32, @floatFromInt(acc)) / 256.0;
            lk[side(player) * 9 + 0] += (if (ok) @as(f32, 1.0) else @as(f32, 0.0)) - p;
        }
    }
    pub fn criticalHit(self: DurationTicks, player: anytype, crit: bool, rate: u8) Error!void {
        if (self.luck) |lk| {
            const p: f32 = @as(f32, @floatFromInt(rate)) / 256.0;
            lk[side(player) * 9 + 1] += (if (crit) @as(f32, 1.0) else @as(f32, 0.0)) - p;
        }
    }
    pub fn damage(self: DurationTicks, player: anytype, roll: u8) Error!void {
        if (self.luck) |lk| {
            lk[side(player) * 9 + 2] += (@as(f32, @floatFromInt(roll)) - 236.0) / 19.0;
        }
    }
    pub fn confused(self: DurationTicks, player: anytype, cfz: bool) Error!void {
        if (self.luck) |lk| {
            lk[side(player) * 9 + 4] += (if (cfz) @as(f32, 1.0) else @as(f32, 0.0)) - 0.5;
        }
    }
    pub fn paralyzed(self: DurationTicks, player: anytype, par: bool) Error!void {
        if (self.luck) |lk| {
            // Exact Showdown Gen 1 probability: rng.chance(u8, 63, 256) (mechanics.zig)
            lk[side(player) * 9 + 3] += (if (par) @as(f32, 1.0) else @as(f32, 0.0)) - (63.0 / 256.0);
        }
    }
    pub fn secondaryChance(self: DurationTicks, player: anytype, proc: bool, rate: u8) Error!void {
        if (self.luck) |lk| {
            const p: f32 = @as(f32, @floatFromInt(rate)) / 256.0;
            const ch: usize = if (rate <= 26) 5 else 6;
            lk[side(player) * 9 + ch] += (if (proc) @as(f32, 1.0) else @as(f32, 0.0)) - p;
        }
    }
    pub fn moveSlot(_: DurationTicks, _: anytype, _: u4, _: anytype, _: u4) Error!void {}
    pub fn multiHit(self: DurationTicks, player: anytype, n: u3) Error!void {
        if (self.luck) |lk| {
            // Exact distribution {2,2,2,3,3,3,4,5}, exact mean 3.0
            lk[side(player) * 9 + 8] += @as(f32, @floatFromInt(n)) - 3.0;
        }
    }
    pub fn duration(_: DurationTicks, _: anytype, _: u4) void {}
    pub fn psywave(_: DurationTicks, _: anytype, _: u8, _: u8) Error!void {}
    pub fn metronome(_: DurationTicks, _: anytype, _: anytype) Error!void {}
    pub fn pp(_: DurationTicks, _: anytype, _: u4) bool {
        return true;
    }
};

/// Player q's observation of the current decision in `game` (e.g. a determinized copy), recomputed from its previous
/// node as hiddenInfoCheck does: its legal options and slot mapping are set in the copy's player; with `write`, its board
/// input (ids, floats, legal, valid, forced) goes to row i of the buffers (not its log events: the caller has those).
/// False when q has no decision now.
fn observeOnly(job: *Job, game: *Game, q: usize, i: usize, write: bool, skip_dmg: bool) !bool {
    const env = job.env;
    const bufs = job.bufs;
    const pl = &game.players[q];
    if (!pl.row) return false;
    var node: rnative.Node = undefined;
    rnative.snapInto(&node.snap, env.tables, &game.battle, game.result, game.knowledge, q, pl.last);
    node.snap.last_damage = game.public_damage[q];
    setPvBinding(&node.snap.opp_pv, game.public_binding[1 - q] > 0);
    node.snap.opp_brn_drops = game.public_brn_drops[1 - q];
    node.snap.opp_par_drops = game.public_par_drops[1 - q];
    node.snap.has_opp_status_drops = true;
    const parent: ?*const rnative.Node = if (pl.parent == NONE) null else &pl.nodes[pl.parent];
    var slots: [pkmn.CHOICES_SIZE]f32 = undefined;
    var input: rmodel.Input = .{};
    var damage: [DAMAGE_W]f32 = @splat(0);
    const ok = if (skip_dmg)
        try rnative.observe(env.tables, parent, pl.sent, &node.snap, &node, &slots, &input)
    else
        try rnative.observeDamage(env.tables, parent, pl.sent, &node.snap, &node, &slots, &input, &damage);
    input.field[28] = publicTrapProb(game.public_binding[1 - q]);
    if (!ok) return false;
    if (pl.current != NONE) pl.nodes[pl.current] = node;
    pl.slot_choice = @splat(NONE);
    var legal: [SLOTS]u8 = @splat(0);
    var mapped: usize = 0;
    for (0..node.snap.n_legal) |c| {
        if (slots[c] < 0) continue;
        const s: usize = @intFromFloat(slots[c]);
        if (s >= SLOTS or pl.slot_choice[s] != NONE) continue;
        pl.slot_choice[s] = @intCast(c);
        legal[s] = 1;
        mapped += 1;
    }
    pl.choices = node.snap.choices;
    pl.n_choices = node.snap.n_legal;
    pl.forced = mapped <= 1 or node.snap.n_legal == 1;
    if (mapped == 0) {
        pl.slot_choice[0] = 0;
        legal[0] = 1;
    }
    if (write) {
        @memcpy(bufs.legal[i * SLOTS ..][0..SLOTS], &legal);
        bufs.valid[i] = 1;
        bufs.forced[i] = @intFromBool(pl.forced);
        bufs.first[i] = 0;
        bufs.n_events[i] = 0;
        const extra = extraFeatures(env, env.tables, &game.battle, &game.knowledge, &game.elapsed, game.public_binding[1 - q], game.public_par_drops[1 - q], game.turn_offset, q, &input);
        const v12 = v12Features(env.tables, &game.battle, &game.knowledge, game.turns_since_progress, &game.hist[q], game.hist_len, q, &input);
        if (skip_dmg and env.tree_compact_f16) {
            const f16_ptr: [*]f16 = @ptrCast(@alignCast(bufs.floats));
            flattenCompactF16(&input, &extra, &v12, bufs.ids[i * IDS ..][0..IDS], f16_ptr[i * COMPACT_FLOATS ..][0..COMPACT_FLOATS]);
        } else {
            flatten(&input, &damage, &extra, &v12, bufs.ids[i * IDS ..][0..IDS], bufs.floats[i * FLOATS ..][0..FLOATS]);
        }
    }
    return true;
}

/// Determinization's leak check: game g and a copy with what player p cannot know about its opponent altered
/// (alterHidden), each determinized from p's view with the same seed: the opponent's side must come out byte for byte the
/// same (with `control`, a public change too: it must not). The result's second field: Pokemon kept for want of a set.
pub fn detLeakCheck(env: *Env, g: usize, p: usize, r: std.Random, control: bool) struct { same: bool, fallbacks: u32 } {
    const game = &env.games[g];
    var a = game.*;
    var b = game.*;
    alterHidden(&b.battle, &game.knowledge, 1 - p, r, control);
    const seed = r.int(u64);
    var fa: u32 = 0;
    var fb: u32 = 0;
    var ra = std.Random.DefaultPrng.init(seed);
    var rb = std.Random.DefaultPrng.init(seed);
    determinize(env, &a, p, ra.random(), &fa);
    determinize(env, &b, p, rb.random(), &fb);
    return .{ .same = std.mem.eql(u8, std.mem.asBytes(&a.battle), std.mem.asBytes(&b.battle)), .fallbacks = fa };
}

// ---------------------------------------------------------------- counterfactual steps

/// Steps a copy of each job's game with the given choices (and dice seed; 0: the game's own) and writes the player's next
/// observation to row i of `bufs` (a scratch set: R = G = n), or ended[i] / outcome[i] (P1's side) when the step ends the
/// game (engine errors and the turn cap: a tie). The real games are not changed. Threads: the environment's.
pub export fn pkrl_branch(env: *Env, n: u32, games: [*]const u32, players: [*]const u8, own: [*]const u8, opp: [*]const u8, seeds: [*]const u64, bufs: *const Buffers) i32 {
    return branchAll(env, n, games, players, own, opp, seeds, null, null, null, bufs);
}

/// pkrl_branch with determinization (ExIt phase 1): job i's copy is first determinized (determinize) from player
/// det_for[i]'s view with seed det_seeds[i] (0: not determinized). observe[i] = 1: no step; row i gets the observation of
/// det_for[i]'s opponent in the determinized copy (its board input and legal slots; not its log events). Otherwise the
/// step, the opponent's slot read against its options in the determinized copy. The same det seed gives the same copy.
pub export fn pkrl_branch_det(env: *Env, n: u32, games: [*]const u32, players: [*]const u8, own: [*]const u8, opp: [*]const u8, seeds: [*]const u64, det_seeds: [*]const u64, det_for: [*]const u8, observe: [*]const u8, bufs: *const Buffers) i32 {
    return branchAll(env, n, games, players, own, opp, seeds, det_seeds, det_for, observe, bufs);
}

fn branchAll(env: *Env, n: u32, games: [*]const u32, players: [*]const u8, own: [*]const u8, opp: [*]const u8, seeds: [*]const u64, det_seeds: ?[*]const u64, det_for: ?[*]const u8, observe: ?[*]const u8, bufs: *const Buffers) i32 {
    const t = @max(1, @min(env.threads, n));
    var jobs: [64]BranchJob = undefined;
    const used = @min(@min(t, jobs.len), env.worker_pool.n_workers + 1);
    for (0..used) |k| jobs[k] = .{ .job = .{ .env = env, .actions = null, .bufs = bufs, .lo = n * k / used, .hi = n * (k + 1) / used }, .games = games, .players = players, .own = own, .opp = opp, .seeds = seeds, .det_seeds = det_seeds, .det_for = det_for, .observe = observe };
    const Dispatch = struct {
        fn call(raw: *anyopaque, k: usize) void {
            const arr: *[64]BranchJob = @ptrCast(@alignCast(raw));
            branchWork(&arr[k]);
        }
    };
    env.worker_pool.dispatch(used, Dispatch.call, @ptrCast(&jobs));
    var code: i32 = 0;
    for (jobs[0..used]) |*j| if (j.job.err) |e| {
        fail("pkrl_branch: {s}", .{@errorName(e)});
        code = -1;
    };
    return code;
}

const BranchJob = struct { job: Job, games: [*]const u32, players: [*]const u8, own: [*]const u8, opp: [*]const u8, seeds: [*]const u64, det_seeds: ?[*]const u64 = null, det_for: ?[*]const u8 = null, observe: ?[*]const u8 = null };

fn branchWork(bj: *BranchJob) void {
    for (bj.job.lo..bj.job.hi) |i| {
        if (bj.games[i] >= bj.job.env.games.len or bj.players[i] > 1) {
            bj.job.err = error.BadBranchJob;
            return;
        }
        const ds: u64 = if (bj.det_seeds) |d| d[i] else 0;
        const df: u8 = if (bj.det_for) |d| d[i] else 0;
        const ob: u8 = if (bj.observe) |o| o[i] else 0;
        branchOne(&bj.job, i, bj.games[i], bj.players[i], bj.own[i], bj.opp[i], bj.seeds[i], ds, df, ob) catch |e| {
            bj.job.err = e;
            return;
        };
    }
}

/// Copy a Game struct while rebasing internal rnative.Game.prev_node pointers into `dst.players[q].nodes`.
/// Without rebasing, copying a Game to/from the stack leaves `prev_node` dangling on multi-ply tree_step calls!
fn copyGame(dst: *Game, src: *const Game) void {
    dst.* = src.*;
    for (0..2) |q| {
        const sp = &src.players[q];
        const dp = &dst.players[q];
        const base = @intFromPtr(&sp.nodes[0]);
        const end = base + @sizeOf(@TypeOf(sp.nodes));
        for (&dp.nodes) |*dn| {
            if (dn.game.prev_node) |pn| {
                const addr = @intFromPtr(pn);
                if (addr >= base and addr < end) {
                    const idx = (addr - base) / @sizeOf(rnative.Node);
                    dn.game.prev_node = &dp.nodes[idx];
                } else {
                    dn.game.prev_node = if (dp.anchor != NONE) &dp.nodes[dp.anchor] else null;
                }
            }
        }
    }
}

fn branchOne(job: *Job, i: usize, g: usize, p: usize, own_slot: u8, opp_slot: u8, seed: u64, det_seed: u64, det_for: u8, observe: u8) !void {
    const env = job.env;
    const bufs = job.bufs;
    bufs.ended[i] = 0;
    bufs.outcome[i] = 0;
    bufs.valid[i] = 0;
    bufs.first[i] = 0;
    bufs.forced[i] = 0;
    bufs.n_events[i] = 0;
    var game: Game = undefined;
    copyGame(&game, &env.games[g]); // (a copy with rebased prev_node pointers: the real game is not touched)
    if (det_seed != 0) {
        var dr = std.Random.DefaultPrng.init(det_seed);
        var fb: u32 = 0;
        determinize(env, &game, det_for, dr.random(), &fb);
        // (the searcher's opponent's options in the determinized copy: its moves may differ)
        const shown = try observeOnly(job, &game, 1 - @as(usize, det_for), i, observe != 0, false);
        if (observe != 0) {
            if (!shown) bufs.valid[i] = 0;
            return;
        }
    }
    var c: [2]pkmn.Choice = undefined;
    for (0..2) |q| {
        const pl = &game.players[q];
        c[q] = if (pl.n_choices > 0) pl.choices[0] else .{};
        if (pl.row and !pl.forced) {
            const a = if (q == p) own_slot else opp_slot;
            const idx = if (a < SLOTS) pl.slot_choice[a] else NONE;
            if (idx != NONE) c[q] = pl.choices[idx] else for (pl.slot_choice) |sc| if (sc != NONE) {
                c[q] = pl.choices[sc];
                break;
            };
        }
    }
    if (seed != 0) game.battle.rng = @TypeOf(game.battle.rng).init(seed);
    const before = game.battle;
    const result = if (env.skip_events) blk: {
        var options = pkmn.battle.options(pkmn.protocol.NULL, DurationTicks{ .el = &game.elapsed, .battle = &game.battle }, pkmn.gen1.calc.NULL);
        break :blk game.battle.update(c[0], c[1], &options) catch {
            bufs.ended[i] = 1;
            return;
        };
    } else blk: {
        var writer: pkmn.protocol.Writer = .{ .buffer = &game.log };
        var options = pkmn.battle.options(pkmn.protocol.FixedLog{ .writer = &writer }, DurationTicks{ .el = &game.elapsed, .battle = &game.battle }, pkmn.gen1.calc.NULL);
        const r = game.battle.update(c[0], c[1], &options) catch {
            bufs.ended[i] = 1;
            return;
        };
        readLog(job, &game, writer.buffer[0..writer.pos]);
        break :blk r;
    };
    game.result = result;
    for (0..2) |side| game.public_damage[side] = publicLastDamageFor(env, &before, &game.battle, c[0], c[1], side, game.public_damage[side]);
    game.public_binding = updatePublicBinding(&before, &game.battle, c[0], c[1], game.public_binding);
    updatePublicStatusDrops(env, &before, &game.battle, c[0], c[1], &game.public_brn_drops, &game.public_par_drops);
    game.knowledge = know.Knowledge.merge(game.knowledge, know.Knowledge.afterTransition(&before, &game.battle, c[0], c[1]));
    recordPublicHistory(&before, &game.battle, c[0], c[1], &game);
    bufs.turn[i] = @intCast(@min(game.battle.turn, 65535));
    if (result.type != .None) {
        bufs.ended[i] = 1;
        bufs.outcome[i] = switch (result.type) {
            .Win => 1,
            .Lose => -1,
            else => 0,
        };
        return;
    }
    if (game.battle.turn -| game.start_turn > env.max_turns) {
        bufs.ended[i] = 1;
        return;
    }
    const last = [2]rnative.Act{ rnative.actOf(&before, &game.battle, 0, c[0]), rnative.actOf(&before, &game.battle, 1, c[1]) };
    const sent = [2]rnative.Option{ rnative.optionOf(&before, 0, c[0]), rnative.optionOf(&before, 1, c[1]) };
    try observePlayer(job, &game, p, last, sent, i, false);
}

// ---------------------------------------------------------------- search trees: stored game states, stepped in batches

/// The bytes of one stored node (a full game copy: battle, both players' observation state, knowledge, tick counts).
pub export fn pkrl_tree_node_bytes() u64 {
    return @sizeOf(Game);
}

/// Room for `capacity` stored nodes (any earlier store is freed); node ids are 0 .. capacity - 1, chosen by the caller.
pub export fn pkrl_tree_reserve(env: *Env, capacity: u32) i32 {
    if (env.tree.len > 0) env.allocator.free(env.tree);
    env.tree = &.{};
    env.tree = env.allocator.alloc(Game, capacity) catch {
        fail("pkrl_tree_reserve: out of memory for {d} nodes", .{capacity});
        return -1;
    };
    return 0;
}

const TreeJob = struct {
    job: Job,
    root: bool,
    ids: [*]const u32, // (roots: the new node; steps: the child)
    games: [*]const u32 = undefined, // (roots)
    det_seeds: [*]const u64 = undefined,
    det_for: [*]const u8 = undefined,
    opp_sp: ?[*]const u16 = null, // (optional belief-sampled opponent species [n * 6])
    opp_mv: ?[*]const u16 = null, // (optional belief-sampled opponent moves [n * 6 * 4])
    own_override: ?[*]const u8 = null, // (optional 0/1: also determinize det_for's own side for 3x3 A1..A2 types)
    own_sp: ?[*]const u16 = null, // (optional belief-sampled own species [n * 6])
    own_mv: ?[*]const u16 = null, // (optional belief-sampled own moves [n * 6 * 4])
    parents: [*]const u32 = undefined, // (steps)
    a1: [*]const u8 = undefined,
    a2: [*]const u8 = undefined,
    seeds: [*]const u64 = undefined,
};

/// Roots: node ids[i] = a copy of game games[i], determinized from player det_for[i]'s view with det_seeds[i] (0: the
/// true state, for checks): what that player cannot know about its opponent, and both sides' hidden durations, sampled
/// (determinize). Rows 2i (P1) and 2i + 1 (P2): each player's board observation of the copy at its decision, valid 0
/// without one (no log events: the caller has the real ones, public to both).
pub export fn pkrl_tree_root(env: *Env, n: u32, ids: [*]const u32, games: [*]const u32, det_seeds: [*]const u64, det_for: [*]const u8, bufs: *const Buffers) i32 {
    return treeAll(env, n, .{ .job = undefined, .root = true, .ids = ids, .games = games, .det_seeds = det_seeds, .det_for = det_for }, bufs);
}

/// Belief-sampled roots: like pkrl_tree_root, but fills opponent side q = 1 - det_for[i] from caller-supplied
/// belief-model team completions `(opp_sp[6i..], opp_mv[24i..])` strictly preserving public knowledge `k.seen[q]` and
/// `k.moves[q]`. When `own_override[i] != 0`, ALSO determinizes own side `p = det_for[i]` from `(own_sp[6i..], own_mv[24i..])`
/// strictly preserving `k.seen[p]` and `k.moves[p]` (for oak 3x3 own-type worlds A1..A_{nA-1}).
pub export fn pkrl_tree_root_belief(
    env: *Env,
    n: u32,
    ids: [*]const u32,
    games: [*]const u32,
    det_seeds: [*]const u64,
    det_for: [*]const u8,
    opp_sp: [*]const u16,
    opp_mv: [*]const u16,
    own_override: [*]const u8,
    own_sp: [*]const u16,
    own_mv: [*]const u16,
    bufs: *const Buffers,
) i32 {
    return treeAll(env, n, .{
        .job = undefined,
        .root = true,
        .ids = ids,
        .games = games,
        .det_seeds = det_seeds,
        .det_for = det_for,
        .opp_sp = opp_sp,
        .opp_mv = opp_mv,
        .own_override = own_override,
        .own_sp = own_sp,
        .own_mv = own_mv,
    }, bufs);
}

/// Steps: node children[i] = node parents[i] after one update with P1 playing slot a1[i] and P2 slot a2[i] (a forced or
/// absent decision plays its only option) under dice seeds[i] (0: the node's own RNG). Rows 2i / 2i + 1: each player's
/// next observation with its log events (valid 0 without a decision); ended[i], outcome[i] (P1's side: 1, -1, 0; 2: an
/// engine error, scored as a tie). Children must be distinct from every parent of the same call.
pub export fn pkrl_tree_step(env: *Env, n: u32, parents: [*]const u32, children: [*]const u32, a1: [*]const u8, a2: [*]const u8, seeds: [*]const u64, bufs: *const Buffers) i32 {
    return treeAll(env, n, .{ .job = undefined, .root = false, .ids = children, .parents = parents, .a1 = a1, .a2 = a2, .seeds = seeds }, bufs);
}

fn treeAll(env: *Env, n: u32, proto: TreeJob, bufs: *const Buffers) i32 {
    const t = @max(1, @min(env.threads, n));
    var jobs: [64]TreeJob = undefined;
    const used = @min(@min(t, jobs.len), env.worker_pool.n_workers + 1);
    for (0..used) |k| {
        jobs[k] = proto;
        jobs[k].job = .{ .env = env, .actions = null, .bufs = bufs, .lo = n * k / used, .hi = n * (k + 1) / used };
    }
    const Dispatch = struct {
        fn call(raw: *anyopaque, k: usize) void {
            const arr: *[64]TreeJob = @ptrCast(@alignCast(raw));
            treeWork(&arr[k]);
        }
    };
    env.worker_pool.dispatch(used, Dispatch.call, @ptrCast(&jobs));
    var code: i32 = 0;
    for (jobs[0..used]) |*j| if (j.job.err) |e| {
        fail("pkrl_tree: {s}", .{@errorName(e)});
        code = -1;
    };
    return code;
}

fn treeWork(tj: *TreeJob) void {
    const env = tj.job.env;
    for (tj.job.lo..tj.job.hi) |i| {
        const bad = tj.ids[i] >= env.tree.len or (if (tj.root) tj.games[i] >= env.games.len or tj.det_for[i] > 1 else tj.parents[i] >= env.tree.len);
        if (bad) {
            tj.job.err = error.BadTreeJob;
            return;
        }
        (if (tj.root) treeRoot(tj, i) else treeStep(tj, i)) catch |e| {
            tj.job.err = e;
            return;
        };
    }
}

fn treeRoot(tj: *TreeJob, i: usize) !void {
    const env = tj.job.env;
    const bufs = tj.job.bufs;
    const game = &env.tree[tj.ids[i]];
    copyGame(game, &env.games[tj.games[i]]);
    if (tj.det_seeds[i] != 0) {
        var dr = std.Random.DefaultPrng.init(tj.det_seeds[i]);
        var fb: u32 = 0;
        if (tj.opp_sp) |osp| {
            const p: usize = tj.det_for[i];
            const q: usize = 1 - p;
            var dur_prng = std.Random.DefaultPrng.init(dr.random().int(u64));
            determinizeSideBelief(env, game, q, dr.random(), osp + i * 6, tj.opp_mv.? + i * 24, &fb);
            if (tj.own_override) |ov| {
                if (ov[i] != 0) {
                    determinizeSideBelief(env, game, p, dr.random(), tj.own_sp.? + i * 6, tj.own_mv.? + i * 24, &fb);
                }
            }
            game.battle.last_damage = game.public_damage[p];
            game.public_damage[q] = game.public_damage[p];
            game.battle.rng = @TypeOf(game.battle.rng).init(dur_prng.random().int(u64));
            resampleDurations(game, dur_prng.random());
        } else {
            determinize(env, game, tj.det_for[i], dr.random(), &fb);
        }
    }
    bufs.ended[i] = 0;
    bufs.outcome[i] = 0;
    bufs.turn[i] = @intCast(@min(game.battle.turn, 65535));
    for (0..2) |q| {
        const r = 2 * i + q;
        bufs.valid[r] = 0;
        bufs.forced[r] = 0;
        bufs.first[r] = 0;
        bufs.n_events[r] = 0;
        _ = try observeOnly(&tj.job, game, q, r, true, env.skip_tree_damage);
    }
}

fn treeStep(tj: *TreeJob, i: usize) !void {
    const env = tj.job.env;
    const bufs = tj.job.bufs;
    const game = &env.tree[tj.ids[i]];
    if (tj.ids[i] != tj.parents[i]) {
        copyGame(game, &env.tree[tj.parents[i]]);
    }
    bufs.ended[i] = 0;
    bufs.outcome[i] = 0;
    bufs.turn[i] = @intCast(@min(game.battle.turn, 65535));
    for (0..2) |q| {
        const r = 2 * i + q;
        bufs.valid[r] = 0;
        bufs.forced[r] = 0;
        bufs.first[r] = 0;
        bufs.n_events[r] = 0;
    }
    var c: [2]pkmn.Choice = undefined;
    for (0..2) |q| {
        const pl = &game.players[q];
        c[q] = if (pl.n_choices > 0) pl.choices[0] else .{};
        if (pl.row and !pl.forced) {
            const a = if (q == 0) tj.a1[i] else tj.a2[i];
            const idx = if (a < SLOTS) pl.slot_choice[a] else NONE;
            if (idx != NONE) c[q] = pl.choices[idx] else for (pl.slot_choice) |sc| if (sc != NONE) {
                c[q] = pl.choices[sc];
                break;
            };
        }
    }
    if (tj.seeds[i] != 0) game.battle.rng = @TypeOf(game.battle.rng).init(tj.seeds[i]);
    const before = game.battle;
    // Live games must only suppress protocol events when `env.skip_events` is set (never on `tree_compact_f16`).
    const result = if (env.skip_events) blk: {
        var options = pkmn.battle.options(pkmn.protocol.NULL, DurationTicks{ .el = &game.elapsed, .battle = &game.battle }, pkmn.gen1.calc.NULL);
        break :blk game.battle.update(c[0], c[1], &options) catch {
            bufs.ended[i] = 1;
            bufs.outcome[i] = 2;
            return;
        };
    } else blk: {
        var writer: pkmn.protocol.Writer = .{ .buffer = &game.log };
        var options = pkmn.battle.options(pkmn.protocol.FixedLog{ .writer = &writer }, DurationTicks{ .el = &game.elapsed, .battle = &game.battle }, pkmn.gen1.calc.NULL);
        const r = game.battle.update(c[0], c[1], &options) catch {
            bufs.ended[i] = 1;
            bufs.outcome[i] = 2;
            return;
        };
        readLog(&tj.job, game, writer.buffer[0..writer.pos]);
        break :blk r;
    };
    game.result = result;
    for (0..2) |side| game.public_damage[side] = publicLastDamageFor(env, &before, &game.battle, c[0], c[1], side, game.public_damage[side]);
    game.public_binding = updatePublicBinding(&before, &game.battle, c[0], c[1], game.public_binding);
    updatePublicStatusDrops(env, &before, &game.battle, c[0], c[1], &game.public_brn_drops, &game.public_par_drops);
    game.knowledge = know.Knowledge.merge(game.knowledge, know.Knowledge.afterTransition(&before, &game.battle, c[0], c[1]));
    recordPublicHistory(&before, &game.battle, c[0], c[1], game);
    bufs.turn[i] = @intCast(@min(game.battle.turn, 65535));
    if (result.type != .None or game.battle.turn -| game.start_turn > env.max_turns) {
        bufs.ended[i] = 1;
        bufs.outcome[i] = switch (result.type) {
            .Win => 1,
            .Lose => -1,
            else => 0,
        };
        return;
    }
    const last = [2]rnative.Act{ rnative.actOf(&before, &game.battle, 0, c[0]), rnative.actOf(&before, &game.battle, 1, c[1]) };
    const sent = [2]rnative.Option{ rnative.optionOf(&before, 0, c[0]), rnative.optionOf(&before, 1, c[1]) };
    for (0..2) |q| try observePlayer(&tj.job, game, q, last, sent, 2 * i + q, env.skip_tree_damage);
}

// ---------------------------------------------------------------- the damage formula, for tests

/// rnative.gen1Damage for n cases (tests: against Showdown's gen1 getDamage). Case k: specs[24k ..] = attacker species,
/// defender species, move (engine numbers), the attacker's max HP, atk, def, spe, spc, the defender's, the attacker's atk,
/// spc and spe boosts, the defender's def, spc and spe boosts, the attacker's and the defender's status (rnative.Status:
/// 0 none, 1 sleep, 2 burn, 4 paralysis), the defender's Reflect and Light Screen, its current HP. Both are active: boosts,
/// then the burn and paralysis drops. out[k]: the damage in HP points.
pub export fn pkrl_damage(env: *Env, n: u32, specs: [*]const i32, out: [*]f64) void {
    for (0..n) |k| {
        const c = specs[k * 24 ..][0..24];
        var ua = rnative.UMon{ .species = @enumFromInt(c[0]), .status = @enumFromInt(@as(u8, @intCast(c[19]))), .hp_pct = 1 };
        var ud = rnative.UMon{ .species = @enumFromInt(c[1]), .status = @enumFromInt(@as(u8, @intCast(c[20]))) };
        ua.types = rnative.speciesTypes(env.tables, ua.species);
        ud.types = rnative.speciesTypes(env.tables, ud.species);
        ua.atk = c[13];
        ua.spa = c[14];
        ua.spd = c[14];
        ua.spe = c[15];
        ud.def = c[16];
        ud.spa = c[17];
        ud.spd = c[17];
        ud.spe = c[18];
        ud.hp_pct = @as(f64, @floatFromInt(c[23])) / @as(f64, @floatFromInt(@max(1, c[8])));
        const fs = struct {
            fn of(x: []const i32) [5]f64 {
                return .{ @floatFromInt(x[0]), @floatFromInt(x[1]), @floatFromInt(x[2]), @floatFromInt(x[3]), @floatFromInt(x[4]) };
            }
        };
        const fa = rnative.estimatedFighter(&ua, fs.of(c[3..8]), true, false, false);
        const fd = rnative.estimatedFighter(&ud, fs.of(c[8..13]), true, c[21] != 0, c[22] != 0);
        out[k] = rnative.gen1Damage(env.tables, fa, fd, @enumFromInt(@as(u8, @intCast(c[2]))));
    }
}

// ---------------------------------------------------------------- checks

/// What player 1 - q cannot know about side q changed in `battle` (hiddenInfoCheck's alteration): its unseen Pokemon
/// (species, moves), its seen Pokemon's exact HP within the same public percentage, their stats, the moves the observer has
/// not seen and their PP, the active's Substitute HP and a sleep counter; with `control`, a public change as well.
fn alterHidden(battle: *BattleT, k: *const know.Knowledge, q: usize, r: std.Random, control: bool) void {
    const foe = &battle.sides[q];
    const active: usize = if (foe.order[0] > 0) foe.order[0] - 1 else 6;
    for (0..6) |slot| {
        const mon = &foe.pokemon[slot];
        if (mon.species == .None) continue;
        if (!k.seen[q][slot]) {
            // an unseen Pokemon: another species with other moves (a valid one: the engine reads them)
            mon.species = @enumFromInt(1 + r.uintLessThan(u8, 151));
            for (&mon.moves) |*m| if (m.id != .None) {
                m.id = @enumFromInt(1 + r.uintLessThan(u8, 164));
            };
            continue;
        }
        // seen: exact HP within the same public percentage, stats, unseen moves and their PP
        if (mon.hp > 1 and events.publicPct(mon.hp - 1, mon.stats.hp) == events.publicPct(mon.hp, mon.stats.hp)) mon.hp -= 1;
        mon.stats.atk +%= 7;
        mon.stats.def +%= 5;
        for (&mon.moves, 0..) |*m, j| {
            var known = false;
            for (k.moves[q][slot]) |km| known = known or (km == m.id and m.id != .None);
            if (!known and m.id != .None) {
                m.id = if (m.id == .Splash) .Teleport else .Splash;
                m.pp = 3;
                if (slot == active) foe.active.moves[j] = m.*;
            }
        }
        if (pkmn.gen1.Status.is(mon.status, .SLP) and !pkmn.gen1.Status.is(mon.status, .EXT)) mon.status = pkmn.gen1.Status.slp(1 + r.uintLessThan(u3, 7));
    }
    if (active < 6) {
        foe.active.stats.atk +%= 7;
        const fv = &foe.active.volatiles;
        if (fv.Substitute) fv.substitute = 1 + r.uintLessThan(u8, 100);
        if (fv.Bide) fv.state +%= 19;
        if (fv.Confusion) fv.confusion = 1 + r.uintLessThan(u3, 4);
        if (fv.disable_move != 0) fv.disable_duration = 1 + r.uintLessThan(u4, 8);
        if (fv.Binding or fv.Thrashing or fv.Bide) fv.attacks = 1 + r.uintLessThan(u3, 3);
        if (!(fv.Thrashing or fv.Rage or fv.Charging or fv.Binding or fv.Bide)) {
            foe.last_selected_move = if (foe.last_selected_move == .Splash) .Tackle else .Splash;
        }
    }
    battle.last_moves[q].index = 1 + r.uintLessThan(u8, 4);
    if (foe.last_used_move == .None or foe.last_used_move == .SKIP_TURN) battle.last_moves[q].counterable ^= 1;
    // Also alter private own-side duration timers, battle RNG, and hidden exact last_damage.
    const own = &battle.sides[1 - q];
    for (&own.pokemon) |*omon| {
        if (pkmn.gen1.Status.is(omon.status, .SLP) and !pkmn.gen1.Status.is(omon.status, .EXT)) omon.status = pkmn.gen1.Status.slp(1 + r.uintLessThan(u3, 7));
    }
    const ov = &own.active.volatiles;
    if (ov.Confusion) ov.confusion = 1 + r.uintLessThan(u3, 4);
    if (ov.disable_move != 0) ov.disable_duration = 1 + r.uintLessThan(u4, 8);
    if (ov.Binding or ov.Thrashing or ov.Bide) ov.attacks = 1 + r.uintLessThan(u3, 3);
    if (battle.last_damage > 0) battle.last_damage = if (battle.last_damage > 2) battle.last_damage - 1 else battle.last_damage + 1;
    battle.rng = @TypeOf(battle.rng).init(r.int(u64));
    // control: a public change as well (the opponent active's HP to a different public percentage), which must show
    if (control and active < 6 and foe.pokemon[active].hp > 0) foe.pokemon[active].hp = if (foe.pokemon[active].hp > foe.pokemon[active].stats.hp / 2) 1 else foe.pokemon[active].stats.hp;
}

/// Whether game `g`'s current observation for player `p` is unchanged when what `p` cannot know about the opponent changes:
/// the opponent's unseen Pokemon (species, moves), its seen Pokemon's exact HP within the same public percentage, their stats,
/// the moves the observer has not seen and their PP, the active's Substitute HP and a sleep counter. Recomputes the
/// observation twice from the same parent node (the true battle and the altered one) and compares the model input, the
/// damage matrix and the legal slots. True when there is nothing to check (no decision row).
pub fn hiddenInfoCheck(env: *Env, g: usize, p: usize, r: std.Random, control: bool) !bool {
    const game = &env.games[g];
    const pl = &game.players[p];
    if (!pl.row) return true;
    const q = 1 - p;
    var altered = game.battle;
    const k = game.knowledge;
    alterHidden(&altered, &k, q, r, control);
    const parent: ?*const rnative.Node = if (pl.parent == NONE) null else &pl.nodes[pl.parent];
    var a: rnative.Node = undefined;
    var b: rnative.Node = undefined;
    var sa: [pkmn.CHOICES_SIZE]f32 = undefined;
    var sb: [pkmn.CHOICES_SIZE]f32 = undefined;
    var xa: rmodel.Input = .{};
    var xb: rmodel.Input = .{};
    var pub_game = game.battle;
    pub_game.last_damage = game.public_damage[p];
    var pub_altered = altered;
    pub_altered.last_damage = game.public_damage[p];
    rnative.snapInto(&a.snap, env.tables, &pub_game, game.result, k, p, pl.last);
    rnative.snapInto(&b.snap, env.tables, &pub_altered, game.result, k, p, pl.last);
    setPvBinding(&a.snap.opp_pv, game.public_binding[q] > 0);
    setPvBinding(&b.snap.opp_pv, game.public_binding[q] > 0);
    a.snap.opp_brn_drops = game.public_brn_drops[q];
    a.snap.opp_par_drops = game.public_par_drops[q];
    a.snap.has_opp_status_drops = true;
    b.snap.opp_brn_drops = game.public_brn_drops[q];
    b.snap.opp_par_drops = game.public_par_drops[q];
    b.snap.has_opp_status_drops = true;
    var ma: [DAMAGE_W]f32 = @splat(0);
    var mb: [DAMAGE_W]f32 = @splat(0);
    const da = try rnative.observeDamage(env.tables, parent, pl.sent, &a.snap, &a, &sa, &xa, &ma);
    const db = try rnative.observeDamage(env.tables, parent, pl.sent, &b.snap, &b, &sb, &xb, &mb);
    xa.field[28] = publicTrapProb(game.public_binding[q]);
    xb.field[28] = publicTrapProb(game.public_binding[q]);
    if (da != db or a.snap.n_legal != b.snap.n_legal) return false;
    if (!std.mem.eql(u8, std.mem.asBytes(&xa), std.mem.asBytes(&xb))) return false;
    if (!std.mem.eql(u8, std.mem.asBytes(&ma), std.mem.asBytes(&mb))) return false;
    const ea = extraFeatures(env, env.tables, &game.battle, &k, &game.elapsed, game.public_binding[q], game.public_par_drops[q], game.turn_offset, p, &xa);
    const eb = extraFeatures(env, env.tables, &altered, &k, &game.elapsed, game.public_binding[q], game.public_par_drops[q], game.turn_offset, p, &xb);
    if (!std.mem.eql(u8, std.mem.asBytes(&ea), std.mem.asBytes(&eb))) return false;
    const va = v12Features(env.tables, &game.battle, &k, game.turns_since_progress, &game.hist[p], game.hist_len, p, &xa);
    const vb = v12Features(env.tables, &altered, &k, game.turns_since_progress, &game.hist[p], game.hist_len, p, &xb);
    if (!std.mem.eql(u8, std.mem.asBytes(&va), std.mem.asBytes(&vb))) return false;
    return std.mem.eql(u8, std.mem.sliceAsBytes(sa[0..a.snap.n_legal]), std.mem.sliceAsBytes(sb[0..b.snap.n_legal]));
}

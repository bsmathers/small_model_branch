//! Do the public tick counts (env.zig Elapsed) give the right posterior of the hidden remaining durations in REAL games?
//! Plays random-legal-action games; at every decision, for each running hidden duration with tick count k, records the
//! TRUE remaining counter r. Under the engine's priors, r given k must be distributed exactly as resampleDurations draws
//! it (uniform on its range for sleep 1-7, confusion 2-5, Thrash/Bide 2-3, Disable 1-8; binding's 3/8, 3/8, 1/8, 1/8).
//! A missed or double-counted tick shows up as r outside the range, or a skewed histogram (chi-square per k).
const std = @import("std");
const env = @import("env");
const pkmn = @import("pkmn");
const support = @import("engine_test_support.zig");
const Status = pkmn.gen1.Status;

const KINDS = [_][]const u8{ "sleep", "confusion", "thrash/bide", "binding", "disable" };
const MAXK = 9;
const MAXR = 9;

fn prior(kind: usize, k: usize, r: usize) f64 {
    // P(initial d = r + k | still running after k ticks), the posterior resampleDurations draws from
    const lo: usize, const hi: usize, const min_left: usize = switch (kind) {
        0 => .{ 1, 7, 1 },
        1 => .{ 2, 5, 1 },
        2 => .{ 2, 3, 1 },
        4 => .{ 1, 8, 1 },
        else => .{ 0, 0, 0 },
    };
    if (kind == 3) { // binding: stored n - 1, n in {2,3,4,5} weights 3,3,1,1; r = n - 1 - k >= 1 between turns
        const w = [_]f64{ 3, 3, 1, 1 };
        var tot: f64 = 0;
        for (w, 0..) |x, j| if (j + 1 >= k + 1) {
            tot += x;
        };
        const j = r + k; // (n - 1 = r + k: index n - 2 = r + k - 1)
        if (r < 1 or j < 1 or j > 4 or tot == 0) return 0;
        return w[j - 1] / tot;
    }
    const a = @max(lo, k + min_left);
    if (a > hi) return 0;
    const d = r + k;
    if (d < a or d > hi) return 0;
    return 1.0 / @as(f64, @floatFromInt(hi - a + 1));
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedTablesAndTwoTeamPools;
    const alloc = init.arena.allocator();
    const tables = try alloc.dupeZ(u8, args[1]);
    const teams_a = try alloc.dupeZ(u8, args[2]);
    const teams_b = try alloc.dupeZ(u8, args[3]);
    const e = env.pkrl_create(1, 1, 11, tables, teams_a, teams_b, 0.5, 1000) orelse return error.Create;
    defer env.pkrl_destroy(e);
    var out: support.Storage = .{};
    var bufs = out.buffers();
    if (env.pkrl_reset(e, &bufs) != 0) return error.Reset;
    var hist: [KINDS.len][MAXK][MAXR]u64 = std.mem.zeroes([KINDS.len][MAXK][MAXR]u64);
    var rng = std.Random.DefaultPrng.init(2026);
    const r = rng.random();
    var games: usize = 0;
    var steps: usize = 0;
    var impossible: usize = 0;
    // (each distinct state counted once: a benched sleeper sits in one (k, remaining) state for many decisions, and
    // counting every one would make the samples dependent; a state is new when its holder's (k, remaining) changes)
    var last: [KINDS.len][2][6]u16 = @splat(@splat(@splat(0xffff)));
    var starts: usize = 0;
    while (games < 30000) {
        const g = &e.games[0];
        // record (k, true remaining) for every running hidden duration, at decisions between turns (at a fainted
        // Pokemon's replacement the turn has stopped part way: binding may have 0 left; resampleDurations allows it)
        const mid_turn = g.battle.sides[0].stored().hp == 0 or g.battle.sides[1].stored().hp == 0;
        for (0..2) |s| {
            if (mid_turn) break;
            const side = &g.battle.sides[s];
            for (side.pokemon, 0..) |mon, i| {
                if (mon.species == .None or !Status.is(mon.status, .SLP) or Status.is(mon.status, .EXT)) continue;
                const k = g.elapsed.sleep[s][i];
                const left = Status.duration(mon.status);
                const key: u16 = @as(u16, k) * 16 + left;
                if (key == last[0][s][i]) continue;
                last[0][s][i] = key;
                if (k < MAXK and left < MAXR) hist[0][k][left] += 1;
                if (prior(0, k, left) == 0) impossible += 1;
            }
            const v = side.active.volatiles;
            const recs = [_]struct { kind: usize, on: bool, k: u8, left: u8 }{
                .{ .kind = 1, .on = v.Confusion, .k = g.elapsed.confusion[s], .left = v.confusion },
                .{ .kind = 2, .on = v.Thrashing or v.Bide, .k = g.elapsed.attacks[s], .left = v.attacks },
                .{ .kind = 3, .on = v.Binding and !v.Thrashing and !v.Bide, .k = g.elapsed.attacks[s], .left = v.attacks },
                .{ .kind = 4, .on = v.disable_duration > 0, .k = g.elapsed.disable[s], .left = v.disable_duration },
            };
            for (recs) |x| {
                if (!x.on) {
                    last[x.kind][s][0] = 0xffff;
                    continue;
                }
                const key: u16 = @as(u16, x.k) * 16 + x.left;
                if (key == last[x.kind][s][0]) continue;
                last[x.kind][s][0] = key;
                if (x.k < MAXK and x.left < MAXR) hist[x.kind][x.k][x.left] += 1;
                if (prior(x.kind, x.k, x.left) == 0) impossible += 1;
            }
        }
        // a random legal action for each player with a decision
        var slots: [2]u8 = .{ 0, 0 };
        for (0..2) |p| {
            var legal: [9]u8 = undefined;
            var n: usize = 0;
            for (0..9) |j| if (out.legal[p * 9 + j] != 0) {
                legal[n] = @intCast(j);
                n += 1;
            };
            if (n > 0) slots[p] = legal[r.uintLessThan(usize, n)];
        }
        if (env.pkrl_step(e, &slots, &bufs) != 0) return error.StepFailed;
        steps += 1;
        if (out.ended[0] != 0) {
            games += 1;
            last = @splat(@splat(@splat(0xffff)));
            starts += 1;
        }
    }
    std.debug.print("{d} games, {d} steps; states impossible under the posterior: {d}\n", .{ games, steps, impossible });
    var failed = impossible != 0;
    for (KINDS, 0..) |name, kind| {
        for (0..MAXK) |k| {
            var n: u64 = 0;
            for (0..MAXR) |x| n += hist[kind][k][x];
            if (n < 60) continue;
            var chi2: f64 = 0;
            var df: usize = 0;
            var line_buf: [256]u8 = undefined;
            var w: std.Io.Writer = .fixed(&line_buf);
            for (0..MAXR) |x| {
                const p = prior(kind, k, x);
                if (p == 0) continue;
                const exp = p * @as(f64, @floatFromInt(n));
                const obs: f64 = @floatFromInt(hist[kind][k][x]);
                chi2 += (obs - exp) * (obs - exp) / exp;
                df += 1;
                w.print(" {d}:{d}/{d:.0}", .{ x, hist[kind][k][x], exp }) catch {};
            }
            df -|= 1;
            // (a broad bound: mean df + 5 sd; df = 0 is a single allowed value, exact)
            const bound = @as(f64, @floatFromInt(df)) + 5 * @sqrt(2 * @as(f64, @floatFromInt(@max(df, 1))));
            const ok = chi2 <= bound;
            if (!ok) failed = true;
            std.debug.print("{s} {s:<11} k={d}: n={d:>7} chi2={d:6.1} (df {d}, bound {d:.1}) remaining:observed/expected{s}\n", .{ if (ok) "PASS" else "FAIL", name, k, n, chi2, df, bound, w.buffered() });
        }
    }
    if (failed) return error.PosteriorMismatch;
    std.debug.print("RESULT posterior matches the true remaining durations in real games\n", .{});
}

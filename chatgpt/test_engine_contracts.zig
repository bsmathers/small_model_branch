//! Small controlled fixtures. Expected outcomes come from move semantics/public
//! history, not from another invocation of the search or matrix solver.
const std = @import("std");
const env = @import("env");
const H = @import("harness");
const pkmn = @import("pkmn");
const support = @import("engine_test_support.zig");
const Storage = support.Storage;
const Move = pkmn.gen1.Move;
const Status = pkmn.gen1.Status;
const P = env.P;

const Job = struct {
    viewer: u8 = 0,
    det_for: u8 = 0,
    slots: [2]u8 = .{ 0, 0 },
    dice: u64 = 12345,
    world: u64 = 0,
};

fn branch(e: *env.Env, job: Job, out: *Storage) !void {
    const bufs = out.buffers();
    const code = env.pkrl_branch_det(e, 1, &.{0}, &.{job.viewer}, &.{job.slots[job.viewer]},
        &.{job.slots[1-job.viewer]}, &.{job.dice}, &.{job.world}, &.{job.det_for}, &.{0}, &bufs);
    if (code != 0) return error.BranchFailed;
}

fn step(e: *env.Env, slots: [2]u8, out: *Storage) !void {
    const bufs = out.buffers();
    if (env.pkrl_step(e, &slots, &bufs) != 0) return error.StepFailed;
    if (out.ended[0] != 0) return error.UnexpectedGameEnd;
}

fn event(out: *const Storage, row: usize, kind: P.ArgType, side: u8, reason: ?u8) bool {
    for (0..out.n_events[row]) |i| {
        const ev = out.events[(row*env.MAX_EVENTS+i)*12..][0..12];
        if (ev[0] == @intFromEnum(kind) and ev[1] == side and (reason == null or ev[8] == reason.?)) return true;
    }
    return false;
}

fn checkLeaf(out: *const Storage) !void {
    if (out.ended[0] != 0 or out.valid[0] == 0) return error.ExpectedNonterminalDecision;
}

fn activeIndex(e: *env.Env, side: usize) usize {
    return e.games[0].battle.sides[side].order[0]-1;
}

// Fixture edits change moves, so rebuild slots through the REAL feature encoder.
// Semantic tests below independently check which move/species each slot executes.
fn refreshSlots(e: *env.Env, side: usize) !void {
    const g = &e.games[0];
    const pl = &g.players[side];
    var node: H.rnative.Node = undefined;
    H.rnative.snapInto(&node.snap, e.tables, &g.battle, g.result, g.knowledge, side, pl.last);
    const parent = if (pl.parent == 255) null else &pl.nodes[pl.parent];
    var slots: [pkmn.CHOICES_SIZE]f32 = @splat(-1);
    var input: H.rmodel.Input = .{};
    var damage: [H.rnative.DAMAGE_W]f32 = @splat(0);
    if (!try H.rnative.observeDamage(e.tables, parent, pl.sent, &node.snap, &node, &slots, &input, &damage)) return error.NoDecision;
    pl.slot_choice = @splat(255);
    var mapped: usize = 0;
    for (0..node.snap.n_legal) |i| {
        if (slots[i] < 0) continue;
        const slot: usize = @intFromFloat(slots[i]);
        if (slot >= 9 or pl.slot_choice[slot] != 255) continue;
        pl.slot_choice[slot] = @intCast(i);
        mapped += 1;
    }
    pl.choices = node.snap.choices;
    pl.n_choices = node.snap.n_legal;
    pl.row = true;
    pl.forced = mapped <= 1;
}

fn setMoves(e: *env.Env, side: usize, moves: [4]Move) !void {
    const s = &e.games[0].battle.sides[side];
    const mon = &s.pokemon[activeIndex(e, side)];
    for (moves, 0..) |move, i| mon.moves[i] = .{ .id = move, .pp = if (move == .None) 0 else 32 };
    s.active.moves = mon.moves;
    try refreshSlots(e, side);
}

fn harmless(e: *env.Env) !void {
    try setMoves(e, 0, .{ .Splash, .None, .None, .None });
    try setMoves(e, 1, .{ .Splash, .None, .None, .None });
}

fn fresh(rng: std.Random) u64 {
    var seed = rng.int(u64);
    while (seed == 0) seed = rng.int(u64);
    return seed;
}

fn rowEqual(a: *const Storage, ar: usize, b: *const Storage, br: usize) bool {
    if (a.valid[ar] != b.valid[br] or a.forced[ar] != b.forced[br] or a.first[ar] != b.first[br]) return false;
    if (a.valid[ar] == 0) return true; // Contents of invalid rows are unspecified scratch.
    if (!std.mem.eql(i16, a.ids[ar*env.IDS..][0..env.IDS], b.ids[br*env.IDS..][0..env.IDS])) return false;
    if (!std.mem.eql(f32, a.floats[ar*env.FLOATS..][0..env.FLOATS], b.floats[br*env.FLOATS..][0..env.FLOATS])) return false;
    if (!std.mem.eql(u8, a.legal[ar*9..][0..9], b.legal[br*9..][0..9])) return false;
    if (a.n_events[ar] != b.n_events[br]) return false;
    const n = @as(usize, a.n_events[ar])*12;
    return std.mem.eql(u8, a.events[ar*env.MAX_EVENTS*12..][0..n], b.events[br*env.MAX_EVENTS*12..][0..n]);
}

fn branchReplay(e: *env.Env) !void {
    try harmless(e);
    var a: Storage = .{};
    var b: Storage = .{};
    var real: Storage = .{};
    for (0..16) |_| {
        const before = e.games[0].battle;
        const stats = e.stats;
        try branch(e, .{ .dice = 0 }, &a);
        try branch(e, .{ .viewer = 1, .dice = 0 }, &b);
        if (!std.meta.eql(before, e.games[0].battle) or !std.meta.eql(stats, e.stats)) return error.BranchMutatedLiveState;
        try step(e, .{0, 0}, &real);
        if (!rowEqual(&a, 0, &real, 0) or !rowEqual(&b, 0, &real, 1)) return error.BranchDiffersFromActualStep;
    }
}

fn publicChangeControl(e: *env.Env) !void {
    try harmless(e);
    var a: Storage = .{};
    var b: Storage = .{};
    const first = try support.publicInput(e, 0);
    try branch(e, .{}, &a);
    const mon = &e.games[0].battle.sides[0].pokemon[activeIndex(e, 0)];
    mon.hp = mon.stats.hp/2;
    if (std.meta.eql(first, try support.publicInput(e, 0))) return error.FixtureMissedPublicHPChange;
    try branch(e, .{}, &b);
    try checkLeaf(&a);
    try checkLeaf(&b);
    if (rowEqual(&a, 0, &b, 0)) return error.BranchIgnoredPublicHPChange;
}

fn batchOrder(e: *env.Env) !void {
    try harmless(e);
    var a: Storage = .{};
    var b: Storage = .{};
    var batch: Storage = .{};
    try branch(e, .{ .slots = .{0, 4}, .dice = 11, .world = 333 }, &a);
    try branch(e, .{ .slots = .{4, 4}, .dice = 22, .world = 444 }, &b);
    try checkLeaf(&a);
    try checkLeaf(&b);
    const bufs = batch.buffers();
    if (env.pkrl_branch_det(e, 2, &.{0, 0}, &.{0, 0}, &.{0, 4}, &.{4, 4},
        &.{11, 22}, &.{333, 444}, &.{0, 0}, &.{0, 0}, &bufs) != 0) return error.BranchFailed;
    if (!rowEqual(&a, 0, &batch, 0) or !rowEqual(&b, 0, &batch, 1)) return error.BatchChangedBranches;
    if (env.pkrl_branch_det(e, 2, &.{0, 0}, &.{0, 0}, &.{4, 0}, &.{4, 4},
        &.{22, 11}, &.{444, 333}, &.{0, 0}, &.{0, 0}, &bufs) != 0) return error.BranchFailed;
    if (!rowEqual(&a, 0, &batch, 1) or !rowEqual(&b, 0, &batch, 0)) return error.JobOrderChangedBranches;
}

fn moveSlots(e: *env.Env) !void {
    try harmless(e);
    try setMoves(e, 0, .{ .ThunderWave, .Splash, .Recover, .Tackle });
    const expected = [_]Move{ .Recover, .Splash, .Tackle, .ThunderWave };
    var out: Storage = .{};
    for (expected, 0..) |move, slot| {
        try branch(e, .{ .slots = .{@intCast(slot), 0} }, &out);
        try checkLeaf(&out);
        var found = false;
        for (0..out.n_events[0]) |i| {
            const ev = out.events[i*12..][0..12];
            if (ev[0] == @intFromEnum(P.ArgType.Move) and ev[1] == 1) {
                if (ev[5] != @intFromEnum(move)) return error.WrongMoveForSlot;
                found = true;
            }
        }
        if (!found) return error.MissingMoveEvent;
    }
}

fn switchSlots(e: *env.Env) !void {
    try harmless(e);
    const side = &e.games[0].battle.sides[0];
    var reserves: [5]pkmn.gen1.Species = undefined;
    var n: usize = 0;
    for (side.pokemon, 0..) |mon, i| {
        if (i == activeIndex(e, 0)) continue;
        reserves[n] = mon.species;
        n += 1;
    }
    // Independent semantic expectation: reserves ordered by species name.
    std.mem.sort(pkmn.gen1.Species, &reserves, {}, struct {
        fn less(_: void, a: pkmn.gen1.Species, b: pkmn.gen1.Species) bool {
            return std.mem.lessThan(u8, @tagName(a), @tagName(b));
        }
    }.less);
    var out: Storage = .{};
    for (reserves, 0..) |species, i| {
        try branch(e, .{ .slots = .{@intCast(i+4), 0} }, &out);
        try checkLeaf(&out);
        var found = false;
        for (0..out.n_events[0]) |j| {
            const ev = out.events[j*12..][0..12];
            if (ev[0] == @intFromEnum(P.ArgType.Switch) and ev[1] == 1) {
                if (ev[2] != @intFromEnum(species)) return error.WrongPokemonForSlot;
                found = true;
            }
        }
        if (!found) return error.MissingSwitchEvent;
    }
}

fn sleepInvariance(e: *env.Env, sleeper: usize, observer: usize) !void {
    try harmless(e);
    const mon = &e.games[0].battle.sides[sleeper].pokemon[activeIndex(e, sleeper)];
    mon.status = Status.slp(1);
    const first = try support.publicInput(e, observer);
    mon.status = Status.slp(2);
    if (!std.meta.eql(first, try support.publicInput(e, observer))) return error.FixtureInputsDiffer;
    var counts: [2]usize = .{0, 0};
    var a: Storage = .{};
    var b: Storage = .{};
    var same = true;
    var slots: [2]u8 = .{0, 0};
    slots[1-sleeper] = 4; // A switch cannot attack or re-inflict sleep after waking.
    for (1..33) |i| {
        const job = Job{ .viewer = @intCast(sleeper), .det_for = @intCast(observer), .slots = slots,
                         .dice = i*123456789, .world = i*987654321 };
        mon.status = Status.slp(1);
        try branch(e, job, &a);
        mon.status = Status.slp(2);
        try branch(e, job, &b);
        try checkLeaf(&a);
        try checkLeaf(&b);
        counts[0] += @intFromBool(a.ids[6] == 0);
        counts[1] += @intFromBool(b.ids[6] == 0);
        same = same and rowEqual(&a, 0, &b, 0);
    }
    std.debug.print("    wake counts {d}/32 vs {d}/32\n", .{counts[0], counts[1]});
    if (!same) return error.HiddenSleepCounterLeak;
}

fn ownSleepP1(e: *env.Env) !void { try sleepInvariance(e, 0, 0); }
fn ownSleepP2(e: *env.Env) !void { try sleepInvariance(e, 1, 1); }
fn opponentSleep(e: *env.Env) !void { try sleepInvariance(e, 1, 0); }
fn opponentSleepP2(e: *env.Env) !void { try sleepInvariance(e, 0, 1); }

fn confusionInvariance(e: *env.Env, confused: usize, observer: usize) !void {
    try harmless(e);
    const vol = &e.games[0].battle.sides[confused].active.volatiles;
    vol.Confusion = true;
    vol.confusion = 1;
    const first = try support.publicInput(e, observer);
    vol.confusion = 2;
    if (!std.meta.eql(first, try support.publicInput(e, observer))) return error.FixtureInputsDiffer;
    var counts: [2]usize = .{0, 0};
    var a: Storage = .{};
    var b: Storage = .{};
    var same = true;
    var slots: [2]u8 = .{0, 0};
    slots[1-confused] = 4;
    for (1..33) |i| {
        const job = Job{ .viewer = @intCast(confused), .det_for = @intCast(observer), .slots = slots,
                         .dice = i*123456789, .world = i*987654321 };
        vol.confusion = 1;
        try branch(e, job, &a);
        vol.confusion = 2;
        try branch(e, job, &b);
        try checkLeaf(&a);
        try checkLeaf(&b);
        counts[0] += @intFromBool(event(&a, 0, .End, 1, @intFromEnum(P.End.Confusion)+1));
        counts[1] += @intFromBool(event(&b, 0, .End, 1, @intFromEnum(P.End.Confusion)+1));
        same = same and rowEqual(&a, 0, &b, 0);
    }
    std.debug.print("    confusion ended {d}/32 vs {d}/32\n", .{counts[0], counts[1]});
    if (!same) return error.HiddenConfusionCounterLeak;
}

fn ownConfusion(e: *env.Env) !void { try confusionInvariance(e, 0, 0); }
fn opponentConfusion(e: *env.Env) !void { try confusionInvariance(e, 1, 0); }
fn ownConfusionP2(e: *env.Env) !void { try confusionInvariance(e, 1, 1); }
fn opponentConfusionP2(e: *env.Env) !void { try confusionInvariance(e, 0, 1); }

fn sleepHistory(e: *env.Env) !void {
    try harmless(e);
    const mon = &e.games[0].battle.sides[1].pokemon[activeIndex(e, 1)];
    mon.status = Status.slp(7);
    var out: Storage = .{};
    for (0..6) |_| {
        try step(e, .{0, 0}, &out);
        if (!event(&out, 0, .Cant, 2, @intFromEnum(P.Cant.Sleep)+1)) return error.ExpectedPublicSleepContinuation;
    }
    if (Status.duration(mon.status) != 1) return error.FixtureWrongRemainingDuration;
    var awake: usize = 0;
    for (1..65) |i| {
        try branch(e, .{ .viewer = 1, .det_for = 0, .dice = i*123456789, .world = i*987654321 }, &out);
        try checkLeaf(&out);
        awake += @intFromBool(out.ids[6] == 0);
    }
    std.debug.print("    after six observed sleep turns, woke {d}/64; required 64/64\n", .{awake});
    if (awake != 64) return error.SleepPosteriorIgnoresPublicHistory;
}

fn restHistory(e: *env.Env) !void {
    try harmless(e);
    const mon = &e.games[0].battle.sides[1].pokemon[activeIndex(e, 1)];
    mon.status = Status.slf(2);
    var out: Storage = .{};
    try step(e, .{0, 0}, &out);
    for (1..33) |i| {
        try branch(e, .{ .viewer = 1, .det_for = 0, .dice = i*123456789, .world = i*987654321 }, &out);
        try checkLeaf(&out);
        if (out.ids[6] != 0) return error.DeterministicRestTimerChanged;
    }
}

fn probability(count: usize, trials: usize, p: f64) !void {
    const expected = @as(f64, @floatFromInt(trials))*p;
    const tolerance = 6*@sqrt(expected*(1-p))+1;
    std.debug.print("    observed {d}/{d}, expected {d:.2} +/- {d:.2}\n", .{count, trials, expected, tolerance});
    if (@abs(@as(f64, @floatFromInt(count))-expected) > tolerance) return error.WrongChanceFrequency;
}

fn paralysis(e: *env.Env) !void {
    try harmless(e);
    e.games[0].battle.sides[0].pokemon[activeIndex(e, 0)].status = Status.init(.PAR);
    var rng = std.Random.DefaultPrng.init(84123);
    var out: Storage = .{};
    var count: usize = 0;
    for (0..4096) |_| {
        try branch(e, .{ .dice = fresh(rng.random()) }, &out);
        try checkLeaf(&out);
        count += @intFromBool(event(&out, 0, .Cant, 1, @intFromEnum(P.Cant.Paralysis)+1));
    }
    // This engine's Gen 1 threshold is 63/256, not an idealized 1/4.
    try probability(count, 4096, 63.0/256.0);
}

fn accuracy(e: *env.Env) !void {
    try harmless(e);
    try setMoves(e, 0, .{ .DragonRage, .None, .None, .None });
    var rng = std.Random.DefaultPrng.init(91487);
    var out: Storage = .{};
    var misses: usize = 0;
    for (0..32768) |_| {
        try branch(e, .{ .dice = fresh(rng.random()) }, &out);
        try checkLeaf(&out);
        misses += @intFromBool(event(&out, 0, .Miss, 1, null));
    }
    try probability(misses, 32768, 1.0/256.0);
}

fn confusionSelfHit(e: *env.Env) !void {
    try harmless(e);
    const vol = &e.games[0].battle.sides[0].active.volatiles;
    vol.Confusion = true;
    vol.confusion = 3; // Still confused after decrement, independent of the hit coin flip.
    var rng = std.Random.DefaultPrng.init(62217);
    var out: Storage = .{};
    var hits: usize = 0;
    for (0..4096) |_| {
        try branch(e, .{ .dice = fresh(rng.random()) }, &out);
        try checkLeaf(&out);
        hits += @intFromBool(event(&out, 0, .Damage, 1, null));
    }
    try probability(hits, 4096, 0.5);
}

fn terminalSigns(e: *env.Env) !void {
    try harmless(e);
    try setMoves(e, 0, .{ .DragonRage, .None, .None, .None });
    const saved = e.games[0];
    for (0..2) |winner| {
        e.games[0] = saved;
        try setMoves(e, winner, .{ .DragonRage, .None, .None, .None });
        try setMoves(e, 1-winner, .{ .Splash, .None, .None, .None });
        const loser = &e.games[0].battle.sides[1-winner];
        for (&loser.pokemon) |*mon| mon.hp = 0;
        loser.pokemon[activeIndex(e, 1-winner)].hp = 1;
        var out: Storage = .{};
        for (0..2) |viewer| {
            try branch(e, .{ .viewer = @intCast(viewer), .dice = 12345 }, &out);
            const expected: i8 = if (winner == 0) 1 else -1;
            if (out.ended[0] != 1 or out.outcome[0] != expected) return error.WrongTerminalOutcome;
        }
    }
}

fn forcedReplacement(e: *env.Env) !void {
    try harmless(e);
    const saved = e.games[0];
    for (0..2) |attacker| {
        e.games[0] = saved;
        const victim = 1-attacker;
        try setMoves(e, attacker, .{ .DragonRage, .None, .None, .None });
        e.games[0].battle.sides[victim].pokemon[activeIndex(e, victim)].hp = 1;
        var waiting: Storage = .{};
        var replacing: Storage = .{};
        try branch(e, .{ .viewer = @intCast(attacker) }, &waiting);
        try branch(e, .{ .viewer = @intCast(victim) }, &replacing);
        if (waiting.ended[0] != 0 or replacing.ended[0] != 0) return error.ReplacementMistakenForGameEnd;
        if (waiting.valid[0] != 0 or replacing.valid[0] != 1) return error.WrongReplacementDecisionSide;
        for (replacing.legal[0..4]) |legal| if (legal != 0) return error.FaintedPokemonCanChooseMove;
        var switches: usize = 0;
        for (replacing.legal[4..9]) |legal| switches += legal;
        if (switches != 5) return error.MissingLegalReplacements;
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedTablesAndTwoTeamPools;
    const alloc = init.arena.allocator();
    const tables = try alloc.dupeZ(u8, args[1]);
    const teams_a = try alloc.dupeZ(u8, args[2]);
    const teams_b = try alloc.dupeZ(u8, args[3]);
    const Case = struct { name: []const u8, run: *const fn (*env.Env) anyerror!void };
    const cases = [_]Case{
        .{ .name = "branch_equals_actual_step_and_preserves_live_state", .run = branchReplay },
        .{ .name = "visible_HP_change_is_detected_control", .run = publicChangeControl },
        .{ .name = "branch_batch_and_job_order_invariance", .run = batchOrder },
        .{ .name = "move_slots_execute_named_moves", .run = moveSlots },
        .{ .name = "switch_slots_execute_named_species", .run = switchSlots },
        .{ .name = "own_sleep_hidden_counter_P1", .run = ownSleepP1 },
        .{ .name = "own_sleep_hidden_counter_P2", .run = ownSleepP2 },
        .{ .name = "opponent_sleep_hidden_counter_P1_view", .run = opponentSleep },
        .{ .name = "opponent_sleep_hidden_counter_P2_view", .run = opponentSleepP2 },
        .{ .name = "own_confusion_hidden_counter", .run = ownConfusion },
        .{ .name = "opponent_confusion_hidden_counter", .run = opponentConfusion },
        .{ .name = "own_confusion_hidden_counter_P2", .run = ownConfusionP2 },
        .{ .name = "opponent_confusion_hidden_counter_P2_view", .run = opponentConfusionP2 },
        .{ .name = "opponent_sleep_respects_six_observed_turns", .run = sleepHistory },
        .{ .name = "known_Rest_duration_preserved", .run = restHistory },
        .{ .name = "fresh_dice_paralysis_frequency", .run = paralysis },
        .{ .name = "fresh_dice_one_in_256_miss", .run = accuracy },
        .{ .name = "fresh_dice_confusion_self_hit_frequency", .run = confusionSelfHit },
        .{ .name = "terminal_outcomes_both_players_and_views", .run = terminalSigns },
        .{ .name = "forced_replacement_only_victim_decides", .run = forcedReplacement },
    };
    var failed: usize = 0;
    // Reuse the loaded tables/pools, restoring the identical initial game for each case.
    const e = env.pkrl_create(1, 1, 7, tables, teams_a, teams_b, 0.5, 1000) orelse return error.Create;
    defer env.pkrl_destroy(e);
    env.pkrl_set_team_det(e, 1); // Match FullWidthSearch's default.
    var initial: Storage = .{};
    const bufs = initial.buffers();
    if (env.pkrl_reset(e, &bufs) != 0) return error.Reset;
    const initial_game = e.games[0];
    const initial_stats = e.stats;
    for (cases) |case| {
        e.games[0] = initial_game;
        e.stats = initial_stats;
        case.run(e) catch |err| {
            failed += 1;
            std.debug.print("FAIL {s}: {s}\n", .{case.name, @errorName(err)});
            continue;
        };
        std.debug.print("PASS {s}\n", .{case.name});
    }
    std.debug.print("RESULT {d} passed, {d} failed, {d} total\n", .{cases.len-failed, failed, cases.len});
    if (failed != 0) return error.CorrectnessTestsFailed;
}

const std = @import("std");
const env = @import("env");
const H = @import("harness");
const pkmn = @import("pkmn");

const support = @import("engine_test_support.zig");
const Storage = support.Storage;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedTablesAndTwoTeamPools;
    const tables = try init.arena.allocator().dupeZ(u8, args[1]);
    const teams_a = try init.arena.allocator().dupeZ(u8, args[2]);
    const teams_b = try init.arena.allocator().dupeZ(u8, args[3]);
    const e = env.pkrl_create(1, 1, 7, tables, teams_a, teams_b, 0.5, 1000) orelse return error.Create;
    defer env.pkrl_destroy(e);
    var storage: Storage = .{};
    const bufs = storage.buffers();
    if (env.pkrl_reset(e, &bufs) != 0) return error.Reset;
    const active = e.games[0].battle.sides[0].order[0] - 1;
    e.games[0].battle.sides[0].pokemon[active].status = pkmn.gen1.Status.slp(1);
    const one = try support.publicInput(e, 0);
    e.games[0].battle.sides[0].pokemon[active].status = pkmn.gen1.Status.slp(2);
    const two = try support.publicInput(e, 0);
    if (!std.meta.eql(one, two)) return error.PublicInputsDiffer;
    std.debug.print("Public model inputs equal for hidden sleep counters 1 and 2.\n", .{});
    const games = [_]u32{0};
    const players = [_]u8{0};
    const own = [_]u8{0};
    const opp = [_]u8{4}; // switch: avoids damage interfering with the wake check
    const observe = [_]u8{0};
    var wakes: [2]usize = .{0, 0};
    for (1..3) |duration| {
        e.games[0].battle.sides[0].pokemon[active].status = pkmn.gen1.Status.slp(@intCast(duration));
        for (1..33) |seed| {
            const dice = [_]u64{seed * 123456789};
            const worlds = [_]u64{seed * 987654321};
            if (env.pkrl_branch_det(e, 1, &games, &players, &own, &opp, &dice, &worlds, &players, &observe, &bufs) != 0) return error.Branch;
            if (storage.ended[0] != 0 or storage.valid[0] == 0) return error.NoLeaf;
            wakes[duration-1] += @intFromBool(storage.ids[6] == 0);
        }
    }
    std.debug.print("Across 32 fresh dice AND determinization seeds: counter 1 woke {d}/32; counter 2 woke {d}/32.\n", .{wakes[0], wakes[1]});
    // Both roots have the same available information. Same sampled worlds/dice
    // must not expose which private sleep counter the real engine happens to hold.
    if (wakes[0] != wakes[1]) return error.HiddenSleepCounterLeak;
}

const std = @import("std");
const env = @import("env");
const H = @import("harness");
const pkmn = @import("pkmn");

pub const Storage = struct {
    valid: [2]u8 = @splat(0),
    forced: [2]u8 = @splat(0),
    first: [2]u8 = @splat(0),
    ids: [2 * env.IDS]i16 = @splat(0),
    floats: [2 * env.FLOATS]f32 = @splat(0),
    events: [2 * env.MAX_EVENTS * 12]u8 = @splat(0),
    n_events: [2]u8 = @splat(0),
    legal: [2 * env.SLOTS]u8 = @splat(0),
    ended: [2]u8 = @splat(0),
    outcome: [2]i8 = @splat(0),
    turn: [2]u16 = @splat(0),
    priv_ids: [2 * env.PRIV_IDS]i16 = @splat(0),
    priv_floats: [2 * env.PRIV_FLOATS]f32 = @splat(0),

    pub fn buffers(self: *Storage) env.Buffers {
        var out: env.Buffers = undefined;
        inline for (@typeInfo(env.Buffers).@"struct".fields) |f| {
            @field(out, f.name) = &@field(self, f.name);
        }
        return out;
    }
};

const PublicInput = struct {
    board: H.rmodel.Input,
    damage: [H.rnative.DAMAGE_W]f32,
};

pub fn publicInput(e: *env.Env, player: usize) !PublicInput {
    const g = &e.games[0];
    const pl = &g.players[player];
    var node: H.rnative.Node = undefined;
    H.rnative.snapInto(&node.snap, e.tables, &g.battle, g.result, g.knowledge, player, pl.last);
    const parent = if (pl.parent == 255) null else &pl.nodes[pl.parent];
    var slots: [pkmn.CHOICES_SIZE]f32 = undefined;
    var input: H.rmodel.Input = .{};
    var damage: [H.rnative.DAMAGE_W]f32 = @splat(0);
    if (!try H.rnative.observeDamage(e.tables, parent, pl.sent, &node.snap, &node, &slots, &input, &damage)) return error.NoDecision;
    return .{ .board = input, .damage = damage };
}


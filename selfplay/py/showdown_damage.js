// Reference damage for test_damage.py: random Gen 1 cases through Showdown's own gen1 getDamage (@pkmn/sim), at the top of
// the damage roll and without critical hits. Usage: node showdown_damage.js PKMN_SIM_PACKAGE_DIR N SEED > cases.jsonl
// Each line: {"spec": [24 ints, env.zig pkrl_damage's layout], "damage": HP points (multi-hit moves: per hit x 2 or x 3)}
const { createRequire } = require("module");
const req = createRequire(require("path").join(process.argv[2], "package.json"));
const { Battle, Dex } = req("@pkmn/sim");
const N = +process.argv[3], SEED = +process.argv[4];
let x = SEED >>> 0;
const rnd = () => ((x = (x * 1664525 + 1013904223) >>> 0) / 4294967296);
const pick = (a) => a[Math.floor(rnd() * a.length)];
const dex = Dex.forGen(1);
const species = dex.species.all().filter((s) => s.num >= 1 && s.num <= 151 && !s.forme).map((s) => s.id);
const SKIP = new Set(["counter", "bide", "struggle", "metronome", "mirrormove", "transform"]);
const moves = dex.moves.all().filter((m) => m.num >= 1 && m.num <= 164 && !SKIP.has(m.id) && (m.basePower > 0 || m.damage || m.ohko || m.damageCallback)).map((m) => m.id);
const special = ["seismictoss", "nightshade", "sonicboom", "dragonrage", "superfang", "psywave", "horndrill", "fissure", "guillotine", "dreameater", "explosion", "selfdestruct", "doublekick", "pinmissile"];
const STATUS = { "": 0, slp: 1, brn: 2, par: 4 };
const set = (sp, mv) => {
  const ivs = {}, evs = {};
  for (const s of ["hp", "atk", "def", "spa", "spd", "spe"]) {
    ivs[s] = rnd() < 0.5 ? 30 : 2 * Math.floor(rnd() * 16);
    evs[s] = rnd() < 0.5 ? 252 : Math.floor(rnd() * 253);
  }
  ivs.spd = ivs.spa; evs.spd = evs.spa;
  return { name: sp, species: sp, moves: [mv], ivs, evs, level: 100 };
};
let out = [];
for (let k = 0; k < N; k++) {
  const sa = pick(species), sd = pick(species), mv = rnd() < 0.25 ? pick(special) : pick(moves);
  const b = new Battle({ formatid: "gen1customgame" });
  b.setPlayer("p1", { team: [set(sa, mv)] });
  b.setPlayer("p2", { team: [set(sd, "splash")] });
  const a = b.p1.active[0], d = b.p2.active[0];
  const bst = (r) => (r < 0.4 ? 0 : Math.floor(rnd() * 13) - 6);
  const ab = { atk: bst(rnd()), spa: bst(rnd()), spe: bst(rnd()) }, db = { def: bst(rnd()), spa: bst(rnd()), spe: bst(rnd()) };
  ab.spd = ab.spa; db.spd = db.spa;
  b.boost(ab, a, a); b.boost(db, d, d);
  const as = pick(["", "", "brn", "par", "slp"]), ds = pick(["", "", "brn", "par", "slp"]);
  if (as) { a.setStatus(as); if (as === "brn") a.modifyStat("atk", 0.5); if (as === "par") a.modifyStat("spe", 0.25); }
  if (ds) { d.setStatus(ds); if (ds === "brn") d.modifyStat("atk", 0.5); if (ds === "par") d.modifyStat("spe", 0.25); }
  const refl = rnd() < 0.25, ls = rnd() < 0.25;
  if (refl) d.addVolatile("reflect"); if (ls) d.addVolatile("lightscreen");
  d.sethp(1 + Math.floor(rnd() * d.maxhp));
  b.random = (m, n) => (n === undefined ? 0 : n - 1); // (the top of every roll: 255 of 217-255, Psywave 149)
  b.randomChance = () => false; // (no critical hit)
  const move = dex.moves.get(mv);
  let dmg;
  if (move.ohko) {
    dmg = (d.types.some((t) => dex.getEffectiveness && !dex.getImmunity(move.type, t))) ? 0 : (d.getStat("spe") > a.getStat("spe") ? 0 : d.maxhp);
  } else if (mv === "dreameater" && d.status !== "slp") {
    dmg = 0;
  } else {
    dmg = b.actions.getDamage(a, d, mv, true);
    dmg = typeof dmg === "number" ? dmg : 0;
    if (move.multihit) dmg *= Array.isArray(move.multihit) ? 3 : move.multihit;
  }
  const st = (p) => [p.maxhp, p.storedStats.atk, p.storedStats.def, p.storedStats.spe, p.storedStats.spa];
  const spec = [dex.species.get(sa).num, dex.species.get(sd).num, move.num, ...st(a), ...st(d),
    a.boosts.atk, a.boosts.spa, a.boosts.spe, d.boosts.def, d.boosts.spa, d.boosts.spe, STATUS[as], STATUS[ds], refl ? 1 : 0, ls ? 1 : 0, d.hp];
  out.push(JSON.stringify({ spec, damage: dmg, move: mv, a: sa, d: sd, ab, db, as, ds }));
}
console.log(out.join("\n"));

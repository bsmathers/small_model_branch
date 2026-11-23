// Replays pkrl-bench `dump` games (selfplay/zig/src/bench.zig) in Pokémon Showdown's simulator with the same seed and choices,
// and prints, per update, the spectator's log lines (what a replay shows: |split| secrets dropped) with Showdown's turn and
// result, as JSON lines on stdout. The setup and the patches that make Showdown match the engine are diff_replay.js's
// (copied from it by a script, unchanged).
//
//   node ps_log.js SHOWDOWN_DIR DUMP_FILE > PS_LINES
const fs = require('fs');
const path = require('path');
const [showdown, dumpFile] = process.argv.slice(2);
const teamDir = '/';
// SHOWDOWN_DIR: a built pokemon-showdown checkout (dist/sim), or a folder with @pkmn/sim installed (the packaged simulator the
// engine's integration tests use)
const local = fs.existsSync(path.join(showdown, 'dist/sim'));
const sim = require(local ? path.join(showdown, 'dist/sim') : path.join(showdown, 'node_modules/@pkmn/sim'));
const {Battle, Teams, toID} = sim;
const PRNG = local ? require(path.join(showdown, 'dist/sim/prng')).PRNG : sim.PRNG;
const Dex = local ? require(path.join(showdown, 'dist/sim/dex')).Dex : sim.Dex;

// The pkmn engine reproduces Pokémon Showdown *as patched by its integration tests* (src/test/showdown.ts, `patch`): before
// Gen 3, event handlers and queued actions keep "host" order instead of being speed-sorted (a speed tie there makes Showdown
// shuffle with the battle's PRNG: draws the engine never makes), and a few no-op handlers get priorities. PATCH=0 replays
// on stock Showdown instead. FORMAT: gen1ou (default) or "test" (the tests' gen1customgame with their three mods).
const PATCH = process.env.PATCH !== '0';
const FORMAT = process.env.FORMAT === 'test' ? 'gen1customgame@@@Endless Battle Clause,Sleep Clause Mod,Freeze Clause Mod' : 'gen1ou';
if (PATCH) {
  const dex = Dex.mod('gen1');
  dex.data.Rulesets['sleepclausemod'].onSetStatusPriority = -999;
  dex.data.Rulesets['freezeclausemod'].onSetStatusPriority = -998;
  dex.conditions.get('disable').onDisableMovePriority = 7;
}
function insertChoice(choices, midTurn = false) {
  if (Array.isArray(choices)) { for (const c of choices) this.insertChoice(c); return; }
  const choice = choices;
  if (choice.pokemon) choice.pokemon.updateSpeed();
  const actions = this.resolveAction(choice, midTurn);
  let firstIndex = null, lastIndex = null;
  for (const [i, cur] of this.list.entries()) {
    const compared = this.battle.comparePriority(actions[0], cur);
    if (compared <= 0 && firstIndex === null) firstIndex = i;
    if (compared < 0) { lastIndex = i; break; }
  }
  if (firstIndex === null) { this.list.push(...actions); return; }
  if (lastIndex === null) lastIndex = this.list.length;
  const index = firstIndex === lastIndex ? firstIndex : (this.battle.gen > 3) ? this.battle.random(firstIndex, lastIndex + 1) : lastIndex;
  this.list.splice(index, 0, ...actions);
}
function eachEvent(eventid, effect, relayVar) {
  const actives = this.getAllActive();
  if (!effect && this.effect) effect = this.effect;
  if (this.gen >= 3) this.speedSort(actives, (a, b) => b.speed - a.speed);
  for (const pokemon of actives) this.runEvent(eventid, pokemon, null, effect, relayVar);
  if (eventid === 'Weather' && this.gen >= 7) this.eachEvent('Update');
}
function fieldEvent(eventid, targets) {
  const callbackName = `on${eventid}`;
  const getKey = eventid === 'Residual' ? 'duration' : undefined;
  let handlers = this.findFieldEventHandlers(this.field, `onField${eventid}`, getKey);
  for (const side of this.sides) {
    if (side.n < 2 || !side.allySide) handlers = handlers.concat(this.findSideEventHandlers(side, `onSide${eventid}`, getKey));
    for (const active of side.active) {
      if (!active) continue;
      if (eventid === 'SwitchIn') handlers = handlers.concat(this.findPokemonEventHandlers(active, `onAny${eventid}`));
      if (targets && !targets.includes(active)) continue;
      handlers = handlers.concat(this.findPokemonEventHandlers(active, callbackName, getKey));
      handlers = handlers.concat(this.findSideEventHandlers(side, callbackName, undefined, active));
      handlers = handlers.concat(this.findFieldEventHandlers(this.field, callbackName, undefined, active));
      handlers = handlers.concat(this.findBattleEventHandlers(callbackName, getKey, active));
    }
  }
  if (this.gen >= 3) this.speedSort(handlers);
  while (handlers.length) {
    const handler = handlers.shift();
    const effect = handler.effect;
    if (handler.effectHolder.fainted && !(handler.state && handler.state.isSlotCondition)) continue;
    if (eventid === 'Residual' && handler.end && handler.state && handler.state.duration) {
      handler.state.duration--;
      if (!handler.state.duration) {
        const endCallArgs = handler.endCallArgs || [handler.effectHolder, effect.id];
        handler.end.call(...endCallArgs);
        if (this.ended) return;
        continue;
      }
    }
    let handlerEventid = eventid;
    if (handler.effectHolder.sideConditions) handlerEventid = `Side${eventid}`;
    if (handler.effectHolder.pseudoWeather) handlerEventid = `Field${eventid}`;
    if (handler.callback) this.singleEvent(handlerEventid, effect, handler.state, handler.effectHolder, null, null, undefined, handler.callback);
    this.faintMessages();
    if (this.ended) return;
  }
}
function patchBattle(battle) {
  battle.trunc = battle.dex.trunc.bind(battle.dex);
  battle.queue.insertChoice = insertChoice.bind(battle.queue);
  battle.eachEvent = eachEvent.bind(battle);
  battle.fieldEvent = fieldEvent.bind(battle);
}
// helpers.Battle.init(seed) in Showdown mode seeds the battle with newSeed() drawn from a PSRNG seeded with `seed`: four
// 16-bit draws, the first one the most significant
function battleSeed(hex) {
  const p = new PRNG('gen5,' + hex);
  return 'gen5,' + [0, 1, 2, 3].map(() => p.random(0, 0x10000).toString(16).padStart(4, '0')).join('');
}

const STATUS = s => (s & 7) || s === 0x80 ? 'slp' : s & 8 ? 'psn' : s & 16 ? 'brn' : s & 32 ? 'frz' : s & 64 ? 'par' : '';
const psStatus = m => (m.status === 'tox' ? 'psn' : m.status === 'fnt' ? '' : m.status || '');
const packed = {};
// A set without an EVs line gets the maximum in every stat (as the engine's loader and the server's validator do; Teams.import
// alone would leave them at 0)
function team(name) {
  if (packed[name]) return packed[name];
  const text = fs.readFileSync(path.join(teamDir, name), 'utf8');
  const blocks = text.split(/\n\s*\n/).filter(b => b.trim());
  const sets = Teams.import(text);
  sets.forEach((set, i) => {
    if (!/^\s*EVs:/m.test(blocks[i] || '')) set.evs = {hp: 252, atk: 252, def: 252, spa: 252, spd: 252, spe: 252};
    set.ability = 'No Ability';  // (ps_log.js: some team files carry an ability, which this Showdown applies even in Gen 1)
  });
  return (packed[name] = Teams.pack(sets));
}


function spectator(lines) {
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].startsWith('|split|')) { out.push(lines[i + 2]); i += 2; continue; }  // (secret line, then the public one)
    out.push(lines[i]);
  }
  return out;
}
const games = new Map();
for (const line of fs.readFileSync(dumpFile, 'utf8').split('\n')) {
  if (!line.startsWith('{')) continue;
  const m = JSON.parse(line);
  if (m.type === 'start') games.set(m.game, {...m, steps: []});
  else if (m.type === 'step') games.get(m.game).steps.push(m);
}
for (const g of games.values()) {
  const battle = new Battle({formatid: FORMAT, seed: battleSeed(g.seed), strictChoices: false});
  if (PATCH) patchBattle(battle);
  battle.setPlayer('p1', {name: 'P1', team: team(g.p1)});
  battle.setPlayer('p2', {name: 'P2', team: team(g.p2)});
  let seen = 0, ok = true;
  for (const st of g.steps) {
    if (st.update > 0) {
      for (const [k, sid] of [[0, 'p1'], [1, 'p2']]) {
        const input = st.c[k];
        if (input === 'pass') continue;
        const side = battle[sid];
        if (!battle.choose(sid, input.startsWith('move ') && input !== 'move 1' ? 'move ' + toID(input.slice(5)) : input.startsWith('switch ') ? 'switch ' + toID(input.slice(7)) : input)) {
          const req = side.activeRequest && side.activeRequest.active && side.activeRequest.active[0];
          if (!(req && req.moves.length === 1 && battle.choose(sid, 'move 1'))) { ok = false; }
        }
      }
    }
    const lines = spectator(battle.log.slice(seen));
    seen = battle.log.length;
    const result = !battle.ended ? 'None' : !battle.winner ? 'Tie' : battle.winner === 'P1' ? 'Win' : 'Lose';
    console.log(JSON.stringify({game: g.game, update: st.update, ok, turn: battle.turn, result, lines}));
    if (!ok) break;
  }
}

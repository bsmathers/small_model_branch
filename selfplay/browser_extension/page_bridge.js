// Runs in the page's MAIN world on Pokémon Showdown to read `window.app.curRoom`
// (exact live battle protocol log + request JSON) and optionally submit chosen actions.

(() => {
  if (window.__OAK_RBY_BRIDGE_INSTALLED__) return;
  window.__OAK_RBY_BRIDGE_INSTALLED__ = true;

  const SRC_PAGE = "OAK_RBY_PAGE";
  const SRC_CONTENT = "OAK_RBY_CONTENT";

  function findActiveBattleRoom() {
    const app = window.app;
    if (!app) return null;
    if (app.curRoom && app.curRoom.battle) return app.curRoom;
    if (app.curSideRoom && app.curSideRoom.battle) return app.curSideRoom;
    if (app.rooms) {
      let fallback = null;
      for (const id of Object.keys(app.rooms)) {
        const r = app.rooms[id];
        if (!r || !r.battle) continue;
        if (!fallback) fallback = r;
        const el = r.el || (r.$el && r.$el[0]);
        if (el && el.offsetParent !== null) return r;
      }
      if (fallback) return fallback;
    }
    return null;
  }

  function extractLiveSide(sideObj) {
    if (!sideObj) return null;
    try {
      const actArr = sideObj.active;
      const activeSpecies = actArr && actArr.length && actArr[0]
        ? String(actArr[0].speciesForme || actArr[0].name || "")
        : "";
      const pokemon = [];
      const rawMons = sideObj.pokemon || [];
      for (let i = 0; i < rawMons.length; i++) {
        const p = rawMons[i];
        if (!p) continue;
        const boosts = {};
        if (p.boosts) {
          for (const bk of ["atk", "def", "spa", "spd", "spe"]) {
            const bv = Number(p.boosts[bk] || 0);
            if (bv) boosts[bk] = bv;
          }
        }
        const volatiles = p.volatiles ? Object.keys(p.volatiles).filter((k) => Boolean(p.volatiles[k])) : [];
        const moveTrack = Array.isArray(p.moveTrack)
          ? p.moveTrack.map((r) => [String((r && r[0]) || ""), Number((r && r[1]) || 0)])
          : [];
        pokemon.push({
          species: String(p.speciesForme || ""),
          name: String(p.name || ""),
          level: Number(p.level || 100),
          hp: Number(p.hp || 0),
          maxhp: Number(p.maxhp || 100),
          fainted: Boolean(p.fainted),
          status: String(p.status || ""),
          sleep_turns: Number((p.statusData && p.statusData.sleepTurns) || 0),
          boosts,
          volatiles,
          move_track: moveTrack,
        });
      }
      return { id: String(sideObj.sideid || sideObj.id || ""), active_species: activeSpecies, pokemon };
    } catch (_e) {
      return null;
    }
  }

  function extractLiveBattle(b) {
    if (!b) return null;
    try {
      return {
        turn: Number(b.turn || 0),
        at_queue_end: Boolean(b.atQueueEnd),
        current_step: Number(b.currentStep || 0),
        p1: extractLiveSide(b.p1),
        p2: extractLiveSide(b.p2),
      };
    } catch (_e) {
      return null;
    }
  }

  function extractLog(room) {
    const b = room.battle;
    // Live play.pokemonshowdown.com stores protocol lines in `room.battle.stepQueue`
    // (`room.battle.log` is a method, NOT an array!).
    const candidates = [b && b.stepQueue, b && b.log, room && room.log];
    for (const arr of candidates) {
      if (!arr || typeof arr === "function" || !arr.length) continue;
      const out = new Array(arr.length);
      for (let i = 0; i < arr.length; i++) out[i] = String(arr[i] == null ? "" : arr[i]);
      return out;
    }
    return [];
  }

  function snapshotActiveBattle() {
    const room = findActiveBattleRoom();
    if (!room || !room.battle) {
      return {
        active: false,
        hasApp: Boolean(window.app),
        roomId: window.app && window.app.curRoom ? String(window.app.curRoom.id || "") : "",
      };
    }
    const b = room.battle;
    const req = room.request || b.request || null;
    let safeReq = null;
    if (req) {
      try {
        safeReq = JSON.parse(JSON.stringify(req));
      } catch (_e) {
        safeReq = null;
      }
    }
    const log = extractLog(room);
    const live_battle = extractLiveBattle(b);
    const side =
      (safeReq && safeReq.side && safeReq.side.id) ||
      (typeof room.side === "string" && room.side ? room.side : room.side && room.side.id) ||
      (b.mySide && (b.mySide.sideid || b.mySide.id)) ||
      null;
    const waiting = Boolean(
      (safeReq && safeReq.wait) ||
      (room.choice && room.choice.waiting) ||
      b.ended
    );
    return {
      active: true,
      battle_id: String(room.id || b.id || "battle"),
      tier: String(b.tier || ""),
      turn: Number(b.turn || 0),
      ended: Boolean(b.ended),
      waiting,
      rqid: safeReq ? safeReq.rqid : null,
      side,
      log,
      live_battle,
      request: safeReq,
    };
  }

  function executeChoice(choice) {
    const room = findActiveBattleRoom();
    if (!room || !room.battle || room.battle.ended) return false;
    const { showdown_type, showdown_index, command, name } = choice || {};

    const root = room.el || (room.$el && room.$el[0]) || document;
    if (showdown_type === "move" && showdown_index >= 1) {
      const btn = root.querySelector(`button[name="chooseMove"][value="${showdown_index}"]`);
      if (btn && !btn.disabled) {
        btn.click();
        return true;
      }
    } else if (showdown_type === "switch" && showdown_index >= 2) {
      const zeroIdx = showdown_index - 1;
      const btn = root.querySelector(`button[name="chooseSwitch"][value="${zeroIdx}"]`);
      if (btn && !btn.disabled) {
        btn.click();
        return true;
      }
      const targetNorm = String(name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      if (targetNorm) {
        const btns = root.querySelectorAll('button[name="chooseSwitch"]');
        for (const b of btns) {
          if (b.disabled) continue;
          const txt = (b.textContent || "").toLowerCase().replace(/[^a-z0-9]/g, "");
          if (txt.includes(targetNorm)) {
            b.click();
            return true;
          }
        }
      }
    }

    if (command && typeof room.send === "function") {
      room.send(command);
      return true;
    }
    return false;
  }

  let lastSig = "";

  function pollAndEmit(force = false) {
    const snap = snapshotActiveBattle();
    const lb = snap.live_battle || {};
    const sig = snap.active
      ? `${snap.battle_id}|${snap.log.length}|${snap.rqid}|${snap.turn}|${snap.waiting}|${snap.ended}|${lb.at_queue_end ? 1 : 0}|${lb.p2 ? lb.p2.active_species : ""}`
      : `INACTIVE|${snap.hasApp}|${snap.roomId}`;
    if (force || sig !== lastSig) {
      lastSig = sig;
      window.postMessage({ source: SRC_PAGE, type: "BATTLE_STATE", snap }, "*");
    }
  }

  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== SRC_CONTENT) return;
    if (ev.data.type === "REQUEST_STATE") {
      pollAndEmit(true);
    } else if (ev.data.type === "EXECUTE_CHOICE") {
      const ok = executeChoice(ev.data.choice);
      window.postMessage({ source: SRC_PAGE, type: "EXECUTE_RESULT", ok }, "*");
    }
  });

  setInterval(() => pollAndEmit(false), 350);
  setTimeout(() => pollAndEmit(true), 250);
})();

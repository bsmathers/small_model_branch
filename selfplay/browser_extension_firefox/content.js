// Content script (ISOLATED world): reads Showdown battle state directly via Firefox's
// `window.wrappedJSObject` (CSP-immune!) OR via `page_bridge.js` postMessage on Chrome,
// queries the local OakRby5Model server via background.js, renders the HUD, and highlights
// the argmax move/switch button inside Showdown's battle controls.

(() => {
  if (window.__OAK_RBY_CONTENT_INSTALLED__) return;
  window.__OAK_RBY_CONTENT_INSTALLED__ = true;

  const SRC_PAGE = "OAK_RBY_PAGE";
  const SRC_CONTENT = "OAK_RBY_CONTENT";

  const DEFAULT_SETTINGS = {
    serverUrl: "http://127.0.0.1:8765",
    enabled: true,
    highlightButtons: true,
    autoPlay: false,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let lastPred = null;
  let lastSnap = null;
  const lastAutoByBattle = Object.create(null);
  let minimized = false;
  let inFlightKey = null;
  let bridgeSeen = false;
  let lastDirectSig = "";
  let lastActiveBattleId = null;

  chrome.storage.local.get(DEFAULT_SETTINGS, (res) => {
    settings = { ...DEFAULT_SETTINGS, ...(res || {}) };
    updateHudVisibility();
  });

  chrome.storage.onChanged.addListener((changes) => {
    for (const k of Object.keys(changes)) {
      settings[k] = changes[k].newValue;
    }
    updateHudVisibility();
    applyButtonHighlight(lastPred);
    renderHud();
  });

  // ---- Direct Firefox `window.wrappedJSObject` reader (CSP-immune, zero script injection) ----
  function getPageWindow() {
    try {
      if (typeof window.wrappedJSObject !== "undefined" && window.wrappedJSObject) {
        return window.wrappedJSObject;
      }
    } catch (_e) {}
    return null;
  }

  function isGen1SinglesBattleDirect(room) {
    try {
      if (!room || !room.battle) return false;
      const b = room.battle;
      const id = String(room.id || b.id || "").toLowerCase();
      const tier = String(b.tier || "").toLowerCase();
      const gt = String(b.gameType || "").toLowerCase();
      if ((gt && gt !== "singles") || /doubles|triples|multi|freeforall/.test(tier) || /doubles|triples|multi/.test(id)) {
        return false;
      }
      if (Number(b.gen) === 1) return true;
      if (/^battle-gen1(?![0-9])/.test(id)) return true;
      if (/\[gen 1\]/.test(tier)) return true;
    } catch (_e) {}
    return false;
  }

  function hasLiveRequestDirect(room) {
    try {
      const b = room && room.battle;
      if (!b || b.ended) return false;
      return Boolean(room.request || b.request);
    } catch (_e) {
      return false;
    }
  }

  function findActiveBattleRoomDirect(pageWin, preferId = null) {
    try {
      const app = pageWin && pageWin.app;
      if (!app) return null;
      if (preferId && app.rooms && app.rooms[preferId] && isGen1SinglesBattleDirect(app.rooms[preferId])) {
        return app.rooms[preferId];
      }
      const candidates = [];
      const seen = new Set();
      const add = (r) => {
        if (!r || seen.has(r) || !isGen1SinglesBattleDirect(r)) return;
        seen.add(r);
        candidates.push(r);
      };
      add(app.curRoom);
      add(app.curSideRoom);
      if (app.rooms) {
        const keys = Object.keys(app.rooms);
        for (let i = 0; i < keys.length; i++) add(app.rooms[keys[i]]);
      }
      if (!candidates.length) return null;
      const visibleLive = candidates.find((r) => {
        const el = r.el || (r.$el && r.$el[0]);
        return hasLiveRequestDirect(r) && el && el.offsetParent !== null;
      });
      if (visibleLive) return visibleLive;
      const anyLive = candidates.find((r) => hasLiveRequestDirect(r));
      if (anyLive) return anyLive;
      const visibleAny = candidates.find((r) => {
        const el = r.el || (r.$el && r.$el[0]);
        return el && el.offsetParent !== null;
      });
      return visibleAny || candidates[0];
    } catch (_e) {}
    return null;
  }

  function safeCloneFromPage(pageWin, obj) {
    if (!obj) return null;
    try {
      const raw = pageWin.JSON.stringify(obj);
      return raw ? JSON.parse(raw) : null;
    } catch (_e) {
      try {
        return JSON.parse(JSON.stringify(obj));
      } catch (_e2) {
        return null;
      }
    }
  }

  function extractLiveSide(sideObj) {
    if (!sideObj) return null;
    try {
      let activeSpecies = "";
      try {
        const actArr = sideObj.active;
        if (actArr && actArr.length && actArr[0]) {
          activeSpecies = String(actArr[0].speciesForme || actArr[0].name || "");
        }
      } catch (_e) {}

      const pokemon = [];
      const rawMons = sideObj.pokemon;
      const nMons = rawMons ? Number(rawMons.length || 0) : 0;
      for (let i = 0; i < nMons; i++) {
        const p = rawMons[i];
        if (!p) continue;
        const boosts = {};
        try {
          if (p.boosts) {
            for (const bk of ["atk", "def", "spa", "spd", "spe"]) {
              boosts[bk] = Number(p.boosts[bk] || 0);
            }
          }
        } catch (_e) {}
        const volatiles = [];
        try {
          if (p.volatiles) {
            const vk = Object.keys(p.volatiles);
            for (let j = 0; j < vk.length; j++) {
              if (p.volatiles[vk[j]]) volatiles.push(String(vk[j]));
            }
          }
        } catch (_e) {}
        const moveTrack = [];
        try {
          const mt = p.moveTrack;
          const mLen = mt ? Number(mt.length || 0) : 0;
          for (let j = 0; j < mLen; j++) {
            const row = mt[j];
            if (row && row.length) {
              moveTrack.push([String(row[0] || ""), Number(row[1] || 0)]);
            }
          }
        } catch (_e) {}
        let sleepTurns = 0;
        try {
          if (p.statusData && p.statusData.sleepTurns != null) {
            sleepTurns = Number(p.statusData.sleepTurns || 0);
          }
        } catch (_e) {}
        pokemon.push({
          species: String(p.speciesForme || ""),
          name: String(p.name || ""),
          level: Number(p.level || 100),
          hp: Number(p.hp || 0),
          maxhp: Number(p.maxhp || 100),
          fainted: Boolean(p.fainted),
          status: String(p.status || ""),
          sleep_turns: sleepTurns,
          boosts,
          volatiles,
          move_track: moveTrack,
        });
      }
      return {
        id: String(sideObj.sideid || sideObj.id || ""),
        active_species: activeSpecies,
        pokemon,
      };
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

  function extractLogLinesDirect(room, b) {
    // Live play.pokemonshowdown.com stores protocol lines in `room.battle.stepQueue`
    // (`room.battle.log` is a function!). Copy element-by-element to avoid Xray JSON quirks.
    const candidates = [b && b.stepQueue, b && b.log, room && room.log];
    for (let c = 0; c < candidates.length; c++) {
      const arr = candidates[c];
      if (!arr || typeof arr === "function") continue;
      const n = Number(arr.length || 0);
      if (n <= 0) continue;
      const out = new Array(n);
      for (let i = 0; i < n; i++) {
        out[i] = String(arr[i] == null ? "" : arr[i]);
      }
      return out;
    }
    return [];
  }

  function snapshotDirectFirefox() {
    const pageWin = getPageWindow();
    if (!pageWin) return null;
    try {
      const room = findActiveBattleRoomDirect(pageWin);
      if (!room || !room.battle) {
        return {
          active: false,
          hasApp: Boolean(pageWin.app),
          roomId: pageWin.app && pageWin.app.curRoom ? String(pageWin.app.curRoom.id || "") : "",
        };
      }
      const b = room.battle;
      const req = room.request || b.request || null;
      const safeReq = safeCloneFromPage(pageWin, req);
      const log = extractLogLinesDirect(room, b);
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
    } catch (err) {
      return { active: false, readError: String(err) };
    }
  }

  function getBattleRoomContainer(battleId) {
    if (!battleId) return null;
    return document.getElementById("room-" + battleId) || null;
  }

  function executeChoiceDirect(choice) {
    const { showdown_type, showdown_index, command, name, battle_id } = choice || {};
    // Strictly scope DOM clicks to the target battle's room container (#room-<battle_id>) so multi-battle tabs never cross-fire!
    const root = getBattleRoomContainer(battle_id);
    if (root) {
      if (showdown_type === "move" && showdown_index >= 1) {
        const btn = root.querySelector(`button[name="chooseMove"][value="${showdown_index}"]`);
        if (btn && !btn.disabled && btn.offsetParent !== null) {
          btn.click();
          return true;
        }
      } else if (showdown_type === "switch" && showdown_index >= 2) {
        const zeroIdx = showdown_index - 1;
        const btn = root.querySelector(`button[name="chooseSwitch"][value="${zeroIdx}"]`);
        if (btn && !btn.disabled && btn.offsetParent !== null) {
          btn.click();
          return true;
        }
        const targetNorm = String(name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
        if (targetNorm) {
          const allSw = root.querySelectorAll('button[name="chooseSwitch"]');
          for (const b of allSw) {
            if (b.disabled || b.offsetParent === null) continue;
            const txt = (b.textContent || "").toLowerCase().replace(/[^a-z0-9]/g, "");
            if (txt === targetNorm) {
              b.click();
              return true;
            }
          }
        }
      }
    }

    const pageWin = getPageWindow();
    if (pageWin && command) {
      try {
        const room = findActiveBattleRoomDirect(pageWin, battle_id || null);
        if (room && (!battle_id || String(room.id || "") === String(battle_id)) && typeof room.send === "function") {
          room.send(command);
          return true;
        }
      } catch (_e) {}
    }
    return false;
  }

  // ---- Build floating HUD ----
  const hud = document.createElement("div");
  hud.id = "oak-rby-hud";
  hud.innerHTML = `
    <div class="oak-header">
      <div class="oak-title">
        <span class="oak-dot" id="oak-dot"></span>
        <span>Oak RBY 19.5M</span>
      </div>
      <div class="oak-header-btns">
        <button id="oak-btn-refresh" title="Refresh state">&#x21bb;</button>
        <button id="oak-btn-min" title="Minimize">_</button>
      </div>
    </div>
    <div class="oak-body" id="oak-body">
      <div class="oak-status" id="oak-status">Connecting to battle window...</div>
      <div class="oak-board" id="oak-board" style="display:none;"></div>
      <div class="oak-best" id="oak-best" style="display:none;">
        <div class="oak-best-tag" id="oak-best-tag">SAMPLED MOVE (T=1, p≥10%)</div>
        <div class="oak-best-main" id="oak-best-main">—</div>
        <div class="oak-best-sub" id="oak-best-sub"></div>
        <div class="oak-winbar-wrap">
          <div class="oak-winbar-label">
            <span>Win Prob</span>
            <span id="oak-win-pct">50.0%</span>
          </div>
          <div class="oak-winbar">
            <div class="oak-winbar-fill" id="oak-winbar-fill" style="width:50%;"></div>
          </div>
        </div>
        <div class="oak-actions">
          <button id="oak-btn-play" class="oak-play-btn">Play Move</button>
          <label class="oak-auto-label">
            <input type="checkbox" id="oak-chk-auto" />
            <span>Auto</span>
          </label>
        </div>
      </div>
      <div class="oak-policy" id="oak-policy"></div>
      <div class="oak-footer" id="oak-footer"></div>
    </div>
  `;
  document.body.appendChild(hud);

  const elDot = hud.querySelector("#oak-dot");
  const elBody = hud.querySelector("#oak-body");
  const elStatus = hud.querySelector("#oak-status");
  const elBoard = hud.querySelector("#oak-board");
  const elBest = hud.querySelector("#oak-best");
  const elBestTag = hud.querySelector("#oak-best-tag");
  const elBestMain = hud.querySelector("#oak-best-main");
  const elBestSub = hud.querySelector("#oak-best-sub");
  const elWinPct = hud.querySelector("#oak-win-pct");
  const elWinFill = hud.querySelector("#oak-winbar-fill");
  const elPolicy = hud.querySelector("#oak-policy");
  const elFooter = hud.querySelector("#oak-footer");
  const elAuto = hud.querySelector("#oak-chk-auto");

  hud.querySelector("#oak-btn-min").addEventListener("click", () => {
    minimized = !minimized;
    elBody.style.display = minimized ? "none" : "block";
  });

  hud.querySelector("#oak-btn-refresh").addEventListener("click", () => {
    inFlightKey = null;
    lastDirectSig = "";
    const direct = snapshotDirectFirefox();
    if (direct) {
      handleBattleState(direct);
    } else {
      window.postMessage({ source: SRC_CONTENT, type: "REQUEST_STATE" }, "*");
    }
  });

  hud.querySelector("#oak-btn-play").addEventListener("click", () => {
    if (lastPred && lastPred.status === "ok") {
      sendExecuteChoice(lastPred);
    }
  });

  elAuto.addEventListener("change", () => {
    settings.autoPlay = elAuto.checked;
    chrome.storage.local.set({ autoPlay: settings.autoPlay });
  });

  function updateHudVisibility() {
    hud.style.display = settings.enabled ? "block" : "none";
    elAuto.checked = Boolean(settings.autoPlay);
  }

  function sendExecuteChoice(pred) {
    const pol = pred.policy || [];
    const chosenRow = pol.find((r) => r.chosen) || pol[0];
    const choice = {
      battle_id: pred.battle_id || (lastSnap && lastSnap.battle_id) || null,
      showdown_type: pred.showdown_type,
      showdown_index: pred.showdown_index,
      command: pred.command,
      name: chosenRow ? chosenRow.name : "",
    };
    if (!executeChoiceDirect(choice)) {
      window.postMessage({ source: SRC_CONTENT, type: "EXECUTE_CHOICE", choice }, "*");
    }
  }

  function clearButtonHighlight() {
    document.querySelectorAll(".oak-recommended-btn").forEach((el) => {
      el.classList.remove("oak-recommended-btn");
    });
  }

  function applyButtonHighlight(pred) {
    clearButtonHighlight();
    if (!settings.enabled || !settings.highlightButtons || !pred || pred.status !== "ok") return;
    const root = getBattleRoomContainer(pred.battle_id || (lastSnap && lastSnap.battle_id));
    if (!root) return;
    if (pred.showdown_type === "move" && pred.showdown_index >= 1) {
      const btn = root.querySelector(`button[name="chooseMove"][value="${pred.showdown_index}"]`);
      if (btn && !btn.disabled && btn.offsetParent !== null) {
        btn.classList.add("oak-recommended-btn");
      }
    } else if (pred.showdown_type === "switch" && pred.showdown_index >= 2) {
      const zeroIdx = pred.showdown_index - 1;
      const btn = root.querySelector(`button[name="chooseSwitch"][value="${zeroIdx}"]`);
      if (btn && !btn.disabled && btn.offsetParent !== null) {
        btn.classList.add("oak-recommended-btn");
      }
    }
  }

  function setDot(state) {
    elDot.className = "oak-dot " + (state === "ok" ? "oak-dot-ok" : state === "err" ? "oak-dot-err" : "oak-dot-wait");
  }

  function renderHud(errorMsg = null) {
    elAuto.checked = Boolean(settings.autoPlay);

    if (errorMsg) {
      setDot("err");
      elStatus.style.display = "block";
      elStatus.textContent = errorMsg;
      elBoard.style.display = "none";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (!lastSnap || !lastSnap.active) {
      setDot("wait");
      elStatus.style.display = "block";
      if (lastSnap && lastSnap.readError) {
        elStatus.textContent = `Page read error: ${lastSnap.readError}`;
      } else if (lastSnap && lastSnap.roomId) {
        elStatus.textContent = `No active battle (room: ${lastSnap.roomId}).`;
      } else {
        elStatus.textContent = "No active battle window detected.";
      }
      elBoard.style.display = "none";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      elFooter.textContent = "";
      return;
    }

    if (lastSnap.ended) {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = `Battle ended (Turn ${lastSnap.turn}).`;
      elBoard.style.display = "none";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (!lastPred) {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = `Querying OakRby5Model (${lastSnap.battle_id}, T${lastSnap.turn})...`;
      elBoard.style.display = "none";
      elBest.style.display = "none";
      return;
    }

    if (lastPred.status === "wait" || lastPred.status === "no_request") {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = lastPred.message || "Waiting for opponent...";
      elBoard.style.display = "none";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (lastPred.status !== "ok") {
      setDot("err");
      elStatus.style.display = "block";
      elStatus.textContent = lastPred.message || "Model error";
      elBoard.style.display = "none";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    setDot(lastPred.state_summary && lastPred.state_summary.warning ? "err" : "ok");
    elStatus.style.display = "none";
    elBest.style.display = "block";

    // Render parsed board & status sanity check so user can verify every status condition live
    const ss = lastPred.state_summary;
    if (ss) {
      const ownSt = ss.own_status ? ` [${ss.own_status.toUpperCase()}]` : "";
      const oppSt = ss.opp_status ? ` [${ss.opp_status.toUpperCase()}]` : "";
      const ownLabel = `${ss.own_active || "?"} ${ss.own_hp_pct}%${ownSt}`;
      const oppLabel = `${ss.opp_active || "???"} ${ss.opp_hp_pct}%${oppSt}`;
      const fmtMap = (m) =>
        Object.entries(m || {})
          .filter(([, v]) => v && v !== "fnt")
          .map(([k, v]) => `${k}:${v.toUpperCase()}`)
          .join(", ");
      const ownStList = fmtMap(ss.own_statuses);
      const oppStList = fmtMap(ss.opp_statuses);
      const stLine =
        ownStList || oppStList
          ? `<div class="oak-board-st">ST · Me: ${escapeHtml(ownStList || "none")} | Opp: ${escapeHtml(oppStList || "none")}</div>`
          : "";
      const warnLine = ss.warning
        ? `<div class="oak-board-warn">${escapeHtml(ss.warning)}</div>`
        : "";
      elBoard.className = ss.warning ? "oak-board oak-board-err" : "oak-board";
      elBoard.innerHTML = `
        <div class="oak-board-main">${escapeHtml(ownLabel)} vs ${escapeHtml(oppLabel)} · log=${Number(ss.log_lines || 0)}</div>
        ${stLine}
        ${warnLine}
      `;
      elBoard.style.display = "block";
    } else {
      elBoard.style.display = "none";
    }

    const pol = lastPred.policy || [];
    const chosen = pol.find((r) => r.chosen) || pol[0];
    const samp = lastPred.sampling || {};
    if (elBestTag) {
      if (samp.temperature != null && samp.temperature > 0) {
        const minPct = Math.round(Number(samp.min_prob || 0) * 100);
        elBestTag.textContent = `SAMPLED MOVE (T=${samp.temperature}, p≥${minPct}%)`;
      } else {
        elBestTag.textContent = "ARGMAX POLICY MOVE";
      }
    }
    const pctStr = chosen ? `${(chosen.prob * 100).toFixed(1)}%` : "";
    elBestMain.textContent = `${lastPred.label}  [${pctStr}]`;

    const qStr = chosen && chosen.q != null ? ` · Q=${(chosen.q * 100).toFixed(1)}%` : "";
    const swTag = lastPred.force_switch ? " · FORCE SWITCH" : "";
    elBestSub.textContent = `Turn ${lastPred.turn}${swTag} · ${lastPred.command}${qStr}`;

    const wp = Math.max(0, Math.min(1, Number(lastPred.win_prob || 0.5)));
    elWinPct.textContent = `${(wp * 100).toFixed(1)}%`;
    elWinFill.style.width = `${(wp * 100).toFixed(1)}%`;

    const rows = pol.map((r) => {
      const p = (r.prob * 100).toFixed(1);
      const q = r.q != null ? `Q ${(r.q * 100).toFixed(0)}%` : "";
      const cls = r.chosen ? "oak-row oak-row-best" : r.masked_out ? "oak-row oak-row-masked" : "oak-row";
      return `
        <div class="${cls}">
          <div class="oak-row-top">
            <span class="oak-row-name">${r.chosen ? "▶ " : ""}${escapeHtml(r.label)}</span>
            <span class="oak-row-val">${p}%${q ? " · " + q : ""}</span>
          </div>
          <div class="oak-bar"><div class="oak-bar-fill" style="width:${p}%"></div></div>
        </div>
      `;
    });
    elPolicy.innerHTML = rows.join("");

    const m = lastPred.model || {};
    const mParams = m.params ? `${(m.params / 1e6).toFixed(1)}M` : "";
    elFooter.textContent = `${m.arch || "oak"} ${mParams} (${m.device || ""}) · ${lastPred.latency_ms} ms`;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function handleBattleState(snap) {
    lastSnap = snap;
    if (!settings.enabled) return;

    if (!snap || !snap.active || snap.ended) {
      if (snap && snap.ended && snap.battle_id && lastActiveBattleId === snap.battle_id) {
        chrome.runtime.sendMessage({ type: "OAK_RESET", battle_id: snap.battle_id }, () => {});
        delete lastAutoByBattle[snap.battle_id];
        lastActiveBattleId = null;
      }
      inFlightKey = null;
      lastPred = null;
      clearButtonHighlight();
      renderHud();
      return;
    }

    if (lastActiveBattleId && lastActiveBattleId !== snap.battle_id) {
      inFlightKey = null;
      lastPred = null;
      clearButtonHighlight();
      renderHud();
    }
    lastActiveBattleId = snap.battle_id;

    if (snap.waiting || !snap.request) {
      // Clear inFlightKey so clicking Showdown's "Cancel" re-queries and restores highlights cleanly!
      inFlightKey = null;
      lastPred = {
        status: snap.request ? "wait" : "no_request",
        message: snap.request ? "Waiting for opponent..." : `Spectating / waiting for request (${snap.battle_id})...`,
      };
      clearButtonHighlight();
      renderHud();
      return;
    }

    const lb = snap.live_battle || {};
    const lbKey = `${lb.at_queue_end ? 1 : 0}|${lb.p1 ? lb.p1.active_species : ""}|${lb.p2 ? lb.p2.active_species : ""}`;
    const reqKey = `${snap.battle_id}|${snap.log.length}|${snap.rqid}|${lbKey}`;
    if (reqKey === inFlightKey) return;
    inFlightKey = reqKey;

    chrome.runtime.sendMessage(
      {
        type: "OAK_PREDICT",
        payload: {
          battle_id: snap.battle_id,
          log: snap.log,
          request: snap.request,
          side: snap.side,
          live_battle: snap.live_battle || null,
        },
      },
      (resp) => {
        // Drop stale / out-of-order responses if battle state moved on while request was in flight
        if (reqKey !== inFlightKey) return;
        if (!lastSnap || !lastSnap.active || lastSnap.ended || lastSnap.waiting || lastSnap.battle_id !== snap.battle_id || lastSnap.rqid !== snap.rqid) {
          return;
        }
        if (chrome.runtime.lastError) {
          renderHud(`Extension error: ${chrome.runtime.lastError.message}`);
          inFlightKey = null;
          return;
        }
        if (!resp || !resp.ok) {
          const srvMsg = resp && resp.data && resp.data.message ? `Server error: ${resp.data.message}` : `Server offline (${settings.serverUrl}). Start oak_showdown_server.py`;
          renderHud(srvMsg);
          inFlightKey = null;
          return;
        }
        const pred = resp.data;
        lastPred = pred;
        renderHud();
        applyButtonHighlight(pred);

        const hasWarn = Boolean(pred && pred.state_summary && pred.state_summary.warning);
        if (
          settings.autoPlay &&
          pred &&
          pred.status === "ok" &&
          !hasWarn &&
          snap.rqid != null &&
          lastAutoByBattle[snap.battle_id] !== snap.rqid
        ) {
          setTimeout(() => {
            if (
              settings.autoPlay &&
              lastSnap &&
              lastSnap.active &&
              !lastSnap.ended &&
              !lastSnap.waiting &&
              lastSnap.battle_id === snap.battle_id &&
              lastSnap.rqid === snap.rqid &&
              lastPred === pred &&
              lastAutoByBattle[snap.battle_id] !== snap.rqid
            ) {
              lastAutoByBattle[snap.battle_id] = snap.rqid;
              sendExecuteChoice(pred);
            }
          }, 150);
        }
      }
    );
  }

  // Path 1: Receive messages from page_bridge.js (Chrome / Firefox 128+ MAIN world)
  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== SRC_PAGE) return;
    bridgeSeen = true;
    if (ev.data.type === "BATTLE_STATE") {
      handleBattleState(ev.data.snap);
    }
  });

  // Path 2: Native Firefox `window.wrappedJSObject` direct polling (100% CSP-immune!)
  if (getPageWindow()) {
    const pollFirefoxDirect = () => {
      if (bridgeSeen) return;
      const snap = snapshotDirectFirefox();
      if (!snap) return;
      const lb = snap.live_battle || {};
      const sig = snap.active
        ? `${snap.battle_id}|${snap.log.length}|${snap.rqid}|${snap.turn}|${snap.waiting}|${snap.ended}|${lb.at_queue_end ? 1 : 0}|${lb.p1 ? lb.p1.active_species : ""}|${lb.p2 ? lb.p2.active_species : ""}`
        : `INACTIVE|${snap.hasApp}|${snap.roomId}|${snap.readError || ""}`;
      if (sig !== lastDirectSig) {
        lastDirectSig = sig;
        handleBattleState(snap);
      }
    };
    setInterval(pollFirefoxDirect, 350);
    setTimeout(pollFirefoxDirect, 150);
  } else {
    // Non-Firefox fallback if MAIN-world bridge didn't auto-attach
    setTimeout(() => {
      if (!bridgeSeen) {
        const s = document.createElement("script");
        s.src = chrome.runtime.getURL("page_bridge.js");
        s.onload = () => s.remove();
        (document.head || document.documentElement).appendChild(s);
      }
    }, 300);
  }
})();

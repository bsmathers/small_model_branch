// Content script (ISOLATED world): receives live Showdown battle snapshots from page_bridge.js,
// queries the local OakRby5Model server via background.js, renders the floating HUD,
// and highlights the argmax move/switch button inside Showdown's battle controls.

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
  let lastAutoRqid = null;
  let minimized = false;
  let inFlightKey = null;

  chrome.storage.local.get(DEFAULT_SETTINGS, (res) => {
    settings = { ...DEFAULT_SETTINGS, ...res };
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
      <div class="oak-status" id="oak-status">Waiting for active Gen 1 battle...</div>
      <div class="oak-best" id="oak-best" style="display:none;">
        <div class="oak-best-tag">ARGMAX POLICY MOVE</div>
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
          <button id="oak-btn-play" class="oak-play-btn">Play Best Move</button>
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
  const elBest = hud.querySelector("#oak-best");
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
    window.postMessage({ source: SRC_CONTENT, type: "REQUEST_STATE" }, "*");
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
    window.postMessage(
      {
        source: SRC_CONTENT,
        type: "EXECUTE_CHOICE",
        choice: {
          showdown_type: pred.showdown_type,
          showdown_index: pred.showdown_index,
          command: pred.command,
          name: pred.policy && pred.policy[0] ? pred.policy[0].name : "",
        },
      },
      "*"
    );
  }

  function clearButtonHighlight() {
    document.querySelectorAll(".oak-recommended-btn").forEach((el) => {
      el.classList.remove("oak-recommended-btn");
    });
  }

  function applyButtonHighlight(pred) {
    clearButtonHighlight();
    if (!settings.enabled || !settings.highlightButtons || !pred || pred.status !== "ok") return;
    if (pred.showdown_type === "move" && pred.showdown_index >= 1) {
      document
        .querySelectorAll(`button[name="chooseMove"][value="${pred.showdown_index}"]`)
        .forEach((btn) => {
          if (!btn.disabled && btn.offsetParent !== null) {
            btn.classList.add("oak-recommended-btn");
          }
        });
    } else if (pred.showdown_type === "switch" && pred.showdown_index >= 2) {
      const zeroIdx = pred.showdown_index - 1;
      document
        .querySelectorAll(`button[name="chooseSwitch"][value="${zeroIdx}"]`)
        .forEach((btn) => {
          if (!btn.disabled && btn.offsetParent !== null) {
            btn.classList.add("oak-recommended-btn");
          }
        });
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
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (!lastSnap || !lastSnap.active) {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = "No active battle window detected.";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      elFooter.textContent = "";
      return;
    }

    if (lastSnap.ended) {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = `Battle ended (Turn ${lastSnap.turn}).`;
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (!lastPred) {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = "Querying OakRby5Model...";
      elBest.style.display = "none";
      return;
    }

    if (lastPred.status === "wait" || lastPred.status === "no_request") {
      setDot("wait");
      elStatus.style.display = "block";
      elStatus.textContent = lastPred.message || "Waiting for opponent...";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    if (lastPred.status !== "ok") {
      setDot("err");
      elStatus.style.display = "block";
      elStatus.textContent = lastPred.message || "Model error";
      elBest.style.display = "none";
      elPolicy.innerHTML = "";
      return;
    }

    setDot("ok");
    elStatus.style.display = "none";
    elBest.style.display = "block";

    const best = lastPred.policy && lastPred.policy[0];
    const pctStr = best ? `${(best.prob * 100).toFixed(1)}%` : "";
    elBestMain.textContent = `${lastPred.label}  [${pctStr}]`;

    const qStr = best && best.q != null ? ` · Q=${(best.q * 100).toFixed(1)}%` : "";
    const swTag = lastPred.force_switch ? " · FORCE SWITCH" : "";
    elBestSub.textContent = `Turn ${lastPred.turn}${swTag} · ${lastPred.command}${qStr}`;

    const wp = Math.max(0, Math.min(1, Number(lastPred.win_prob || 0.5)));
    elWinPct.textContent = `${(wp * 100).toFixed(1)}%`;
    elWinFill.style.width = `${(wp * 100).toFixed(1)}%`;

    const rows = (lastPred.policy || []).map((r, idx) => {
      const p = (r.prob * 100).toFixed(1);
      const q = r.q != null ? `Q ${(r.q * 100).toFixed(0)}%` : "";
      const cls = idx === 0 ? "oak-row oak-row-best" : "oak-row";
      return `
        <div class="${cls}">
          <div class="oak-row-top">
            <span class="oak-row-name">${escapeHtml(r.label)}</span>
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
      lastPred = null;
      clearButtonHighlight();
      renderHud();
      return;
    }

    if (snap.waiting || !snap.request) {
      lastPred = {
        status: snap.request ? "wait" : "no_request",
        message: snap.request ? "Waiting for opponent..." : "Spectating / waiting for request...",
      };
      clearButtonHighlight();
      renderHud();
      return;
    }

    const reqKey = `${snap.battle_id}|${snap.log.length}|${snap.rqid}`;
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
        },
      },
      (resp) => {
        if (chrome.runtime.lastError) {
          renderHud(`Extension error: ${chrome.runtime.lastError.message}`);
          return;
        }
        if (!resp || !resp.ok) {
          renderHud(`Server offline (${settings.serverUrl}). Start oak_showdown_server.py`);
          inFlightKey = null;
          return;
        }
        lastPred = resp.data;
        renderHud();
        applyButtonHighlight(lastPred);

        if (
          settings.autoPlay &&
          lastPred &&
          lastPred.status === "ok" &&
          snap.rqid != null &&
          snap.rqid !== lastAutoRqid
        ) {
          lastAutoRqid = snap.rqid;
          setTimeout(() => sendExecuteChoice(lastPred), 150);
        }
      }
    );
  }

  let bridgeSeen = false;

  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== SRC_PAGE) return;
    bridgeSeen = true;
    if (ev.data.type === "BATTLE_STATE") {
      handleBattleState(ev.data.snap);
    }
  });

  // Fallback for Firefox (or builds without manifest `world: "MAIN"`): inject page_bridge.js into MAIN world
  setTimeout(() => {
    if (!bridgeSeen) {
      const s = document.createElement("script");
      s.src = chrome.runtime.getURL("page_bridge.js");
      s.onload = () => s.remove();
      (document.head || document.documentElement).appendChild(s);
    }
  }, 150);
})();

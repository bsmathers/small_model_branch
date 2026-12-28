// Background Service Worker: proxies HTTP calls to the local OakRby5Model server
// (avoids HTTPS -> localhost mixed-content restrictions on play.pokemonshowdown.com).

const DEFAULT_SETTINGS = {
  serverUrl: "http://127.0.0.1:8765",
  enabled: true,
  highlightButtons: true,
  autoPlay: false,
};

function getSettings() {
  return new Promise((resolve) => {
    chrome.storage.local.get(DEFAULT_SETTINGS, (stored) => {
      resolve({ ...DEFAULT_SETTINGS, ...(stored || {}) });
    });
  });
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return false;

  if (msg.type === "OAK_HEALTH") {
    (async () => {
      try {
        const { serverUrl } = await getSettings();
        const url = (msg.serverUrl || serverUrl).replace(/\/+$/, "") + "/health";
        const resp = await fetch(url, { method: "GET" });
        const data = await resp.json();
        sendResponse({ ok: resp.ok, data });
      } catch (err) {
        sendResponse({ ok: false, error: String(err) });
      }
    })();
    return true;
  }

  if (msg.type === "OAK_PREDICT") {
    (async () => {
      try {
        const { serverUrl } = await getSettings();
        const url = serverUrl.replace(/\/+$/, "") + "/predict";
        const resp = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(msg.payload),
        });
        const data = await resp.json();
        sendResponse({ ok: resp.ok, data });
      } catch (err) {
        sendResponse({ ok: false, error: String(err) });
      }
    })();
    return true;
  }

  if (msg.type === "OAK_RESET") {
    (async () => {
      try {
        const { serverUrl } = await getSettings();
        const url = serverUrl.replace(/\/+$/, "") + "/reset";
        await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ battle_id: msg.battle_id || null }),
        });
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: String(err) });
      }
    })();
    return true;
  }

  return false;
});

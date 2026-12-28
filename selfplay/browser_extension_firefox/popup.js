const DEFAULT_SETTINGS = {
  serverUrl: "http://127.0.0.1:8765",
  enabled: true,
  highlightButtons: true,
  autoPlay: false,
};

const elUrl = document.getElementById("serverUrl");
const elEnabled = document.getElementById("enabled");
const elHighlight = document.getElementById("highlightButtons");
const elAuto = document.getElementById("autoPlay");
const elStatus = document.getElementById("status");
const elSave = document.getElementById("saveBtn");

function checkHealth(url) {
  elStatus.textContent = "Checking server...";
  chrome.runtime.sendMessage({ type: "OAK_HEALTH", serverUrl: url }, (resp) => {
    if (chrome.runtime.lastError || !resp || !resp.ok) {
      elStatus.textContent = `Offline: ${(resp && resp.error) || "Cannot reach server"}`;
      elStatus.style.color = "#f87171";
      return;
    }
    const d = resp.data || {};
    const mp = d.params ? `${(d.params / 1e6).toFixed(1)}M` : "";
    elStatus.textContent = `Connected: ${d.arch || "oak"} ${mp} (${d.ckpt || ""}, hist=${d.hist_gru_d || 0}, ${d.device || ""})`;
    elStatus.style.color = "#34d399";
  });
}

chrome.storage.local.get(DEFAULT_SETTINGS, (res) => {
  const s = { ...DEFAULT_SETTINGS, ...res };
  elUrl.value = s.serverUrl;
  elEnabled.checked = Boolean(s.enabled);
  elHighlight.checked = Boolean(s.highlightButtons);
  elAuto.checked = Boolean(s.autoPlay);
  checkHealth(s.serverUrl);
});

elSave.addEventListener("click", () => {
  const next = {
    serverUrl: elUrl.value.trim() || DEFAULT_SETTINGS.serverUrl,
    enabled: elEnabled.checked,
    highlightButtons: elHighlight.checked,
    autoPlay: elAuto.checked,
  };
  chrome.storage.local.set(next, () => checkHealth(next.serverUrl));
});

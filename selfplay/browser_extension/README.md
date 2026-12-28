# Oak RBY 19.5M Showdown Browser Extension

Connects an active Pokémon Showdown Gen 1 OU battle tab (`play.pokemonshowdown.com` or local Showdown) to the local 19.5M-parameter `OakRby5Model` adapter server (`selfplay/py/oak_showdown_server.py`) and displays + highlights the argmax policy move.

## 1. Start the Local Model Server
```bash
python3 selfplay/py/oak_showdown_server.py \
  --ckpt /path/to/ema_4400.pt \
  --host 127.0.0.1 --port 8765
```
*(Works on Apple Silicon MPS, CUDA, or CPU; auto-detects `OakRby5Model`, `hist_gru_d=128`, `extra_obs_v2`, `q_head`, or `OakNano`/`OakPerceiver` checkpoints.)*

## 2. Load the Extension in Chrome / Brave / Edge / Arc
1. Open `chrome://extensions`
2. Enable **Developer mode** (top right)
3. Click **Load unpacked** and select `selfplay/browser_extension/`
4. Click the extension icon to verify `Connected: oak_rby5 19.5M ...`
5. Open any Gen 1 OU battle on `https://play.pokemonshowdown.com/` — the floating HUD and gold move-button highlight appear automatically.

## 3. Load the Extension in Firefox (109+)
1. Open `about:debugging#/runtime/this-firefox`
2. Click **Load Temporary Add-on...**
3. Select `selfplay/browser_extension_firefox/manifest.json`
4. Open `https://play.pokemonshowdown.com/` (if prompted for host permissions on the extension icon, click **Always allow on play.pokemonshowdown.com**).

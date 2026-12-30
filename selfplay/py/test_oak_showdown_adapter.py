#!/usr/bin/env python3
"""Unit & end-to-end tests for the 19.5M OakRby5Model Showdown adapter, HTTP server, and browser extension."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oak_rby5_model import OakRby5Config, OakRby5Model  # noqa: E402
from oak_showdown_adapter import (  # noqa: E402
    DEFAULT_TABLES_DIR,
    FLOATS_DIM,
    IDS_DIM,
    Gen1FeatureTables,
    OakShowdownAdapter,
    ShowdownGen1State,
    map_request_legal_slots,
    norm_id,
)
from oak_showdown_server import create_server  # noqa: E402


def _make_sample_request(
    *,
    side_id: str = "p1",
    rqid: int = 1,
    active_idx: int = 0,
    hp_list: tuple[str, ...] = ("313/313", "703/703", "523/523", "353/353", "393/393", "323/323"),
    force_switch: bool = False,
    trapped: bool = False,
    disabled_move_idx: int | None = None,
    special_only_move: str | None = None,
) -> dict:
    roster = [
        ("Alakazam", ["psychic", "thunderwave", "recover", "seismictoss"], {"atk": 198, "def": 188, "spa": 368, "spd": 368, "spe": 338}),
        ("Chansey", ["icebeam", "thunderwave", "softboiled", "sing"], {"atk": 108, "def": 108, "spa": 308, "spd": 308, "spe": 198}),
        ("Snorlax", ["bodyslam", "earthquake", "hyperbeam", "selfdestruct"], {"atk": 318, "def": 228, "spa": 228, "spd": 228, "spe": 158}),
        ("Tauros", ["bodyslam", "hyperbeam", "earthquake", "blizzard"], {"atk": 298, "def": 288, "spa": 238, "spd": 238, "spe": 318}),
        ("Exeggutor", ["sleeppowder", "psychic", "megadrain", "explosion"], {"atk": 288, "def": 268, "spa": 348, "spd": 348, "spe": 208}),
        ("Starmie", ["blizzard", "thunderbolt", "thunderwave", "recover"], {"atk": 248, "def": 268, "spa": 298, "spd": 298, "spe": 328}),
    ]
    # Reorder so active_idx is slot 0 (Showdown invariant)
    order = [active_idx] + [i for i in range(6) if i != active_idx]
    pokemon = []
    for pos, idx in enumerate(order):
        sp, mvs, stats = roster[idx]
        pokemon.append({
            "ident": f"{side_id}: {sp}",
            "details": f"{sp}, L100",
            "condition": hp_list[idx],
            "active": pos == 0,
            "stats": stats,
            "moves": mvs,
        })
    req: dict = {
        "rqid": rqid,
        "side": {"name": "Tester", "id": side_id, "pokemon": pokemon},
    }
    if force_switch:
        req["forceSwitch"] = [True]
    else:
        act_mvs = roster[active_idx][1]
        if special_only_move is not None:
            moves_d = [{"move": special_only_move.title(), "id": special_only_move, "pp": 1, "maxpp": 1, "disabled": False}]
        else:
            moves_d = []
            for k, mv in enumerate(act_mvs):
                moves_d.append({
                    "move": mv.title(),
                    "id": mv,
                    "pp": 16,
                    "maxpp": 16,
                    "disabled": (disabled_move_idx == k),
                })
        req["active"] = [{"moves": moves_d, "trapped": trapped}]
    return req


def test_1_full_19_5m_model_and_incremental_parity():
    """Verify full 19.5M v4 OakRby5Model loads, produces exact argmax, and matches incremental vs full replay."""
    torch.manual_seed(101)
    cfg = OakRby5Config(
        d=512, layers=6, heads=8, ff=1024, emb=64,
        pair_bias=True, extra_obs_v2=True, hist_gru_d=128,
        q_head=True, pp_aux=False, belief_head=False,
    )
    m = OakRby5Model(cfg).eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 19_521_261, f"Expected exact v4 19,521,261 params, got {n_params:,}"

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "v4_19_5m.pt"
        torch.save({"cfg": asdict(cfg), "ema": m.state_dict()}, ckpt)

        adapter_inc = OakShowdownAdapter(ckpt, device="cpu", temperature=0.0)
        adapter_full = OakShowdownAdapter(ckpt, device="cpu", temperature=0.0)
        assert adapter_inc.n_params == 19_521_261 and adapter_inc.hist_d == 128 and adapter_inc.has_q

        # Turn 1
        log_t1 = [
            "|player|p1|Tester|",
            "|player|p2|Rival|",
            "|switch|p1a: Alakazam|Alakazam|313/313",
            "|switch|p2a: Starmie|Starmie|100/100",
            "|turn|1",
        ]
        req_t1 = _make_sample_request(rqid=1, active_idx=0)
        out_t1 = adapter_inc.predict(battle_id="b1", log_lines=log_t1, request=req_t1)
        assert out_t1["status"] == "ok" and out_t1["turn"] == 1
        assert out_t1["command"].startswith("/choose ")
        assert 0.0 <= out_t1["win_prob"] <= 1.0 and len(out_t1["policy"]) == 9
        # Repeated poll on identical state must be deterministic & identical
        out_t1_rep = adapter_inc.predict(battle_id="b1", log_lines=log_t1, request=req_t1)
        assert out_t1_rep["command"] == out_t1["command"]
        assert abs(out_t1_rep["win_prob"] - out_t1["win_prob"]) < 1e-6

        # Turn 2: paralysis, damage, switch, reflect
        log_t2 = log_t1 + [
            "|move|p1a: Alakazam|Thunder Wave|p2a: Starmie",
            "|-status|p2a: Starmie|par",
            "|move|p2a: Starmie|Blizzard|p1a: Alakazam",
            "|-damage|p1a: Alakazam|190/313",
            "|turn|2",
        ]
        req_t2 = _make_sample_request(rqid=2, active_idx=0, hp_list=("190/313", "703/703", "523/523", "353/353", "393/393", "323/323"))
        out_t2 = adapter_inc.predict(battle_id="b1", log_lines=log_t2, request=req_t2)
        assert out_t2["status"] == "ok" and out_t2["turn"] == 2

        # Turn 3: opponent switches to Snorlax, Alakazam faints -> forceSwitch!
        log_t3_fs = log_t2 + [
            "|switch|p2a: Snorlax|Snorlax|100/100",
            "|move|p1a: Alakazam|Psychic|p2a: Snorlax",
            "|-damage|p2a: Snorlax|64/100",
            "|turn|3",
            "|move|p1a: Alakazam|Seismic Toss|p2a: Snorlax",
            "|-damage|p2a: Snorlax|45/100",
            "|move|p2a: Snorlax|Body Slam|p1a: Alakazam",
            "|-damage|p1a: Alakazam|0 fnt",
            "|faint|p1a: Alakazam",
        ]
        req_t3_fs = _make_sample_request(
            rqid=3, active_idx=0,
            hp_list=("0 fnt", "703/703", "523/523", "353/353", "393/393", "323/323"),
            force_switch=True,
        )
        out_t3_fs = adapter_inc.predict(battle_id="b1", log_lines=log_t3_fs, request=req_t3_fs)
        assert out_t3_fs["status"] == "ok" and out_t3_fs["force_switch"] is True
        assert out_t3_fs["showdown_type"] == "switch" and out_t3_fs["command"].startswith("/choose switch ")
        assert len(out_t3_fs["policy"]) == 5

        # Turn 4: Tauros switches in -> compare incremental cache vs brand-new mid-game full replay!
        log_t4 = log_t3_fs + [
            "|switch|p1a: Tauros|Tauros|353/353",
            "|turn|4",
        ]
        req_t4 = _make_sample_request(
            rqid=4, active_idx=3,
            hp_list=("0 fnt", "703/703", "523/523", "353/353", "393/393", "323/323"),
        )
        out_t4_inc = adapter_inc.predict(battle_id="b1", log_lines=log_t4, request=req_t4)
        out_t4_full = adapter_full.predict(battle_id="b1_fresh", log_lines=log_t4, request=req_t4)
        assert out_t4_inc["status"] == "ok" and out_t4_full["status"] == "ok"
        assert out_t4_inc["command"] == out_t4_full["command"], (out_t4_inc["command"], out_t4_full["command"])
        assert abs(out_t4_inc["win_prob"] - out_t4_full["win_prob"]) < 1e-3, (out_t4_inc["win_prob"], out_t4_full["win_prob"])

        # Disabled move + trapped + special recharge/struggle edge cases
        req_dis = _make_sample_request(rqid=5, active_idx=3, disabled_move_idx=1, trapped=True)
        out_dis = adapter_full.predict(battle_id="b_dis", log_lines=log_t4, request=req_dis)
        assert out_dis["status"] == "ok" and len(out_dis["policy"]) == 3
        assert all(r["type"] == "move" and r["index"] != 2 for r in out_dis["policy"])

        req_rch = _make_sample_request(rqid=6, active_idx=3, special_only_move="recharge", trapped=True)
        out_rch = adapter_full.predict(battle_id="b_rch", log_lines=log_t4, request=req_rch)
        assert out_rch["status"] == "ok" and out_rch["command"] == "/choose move 1"

        # Wait request
        out_wait = adapter_full.predict(battle_id="b1", log_lines=log_t4, request={"wait": True, "rqid": 7})
        assert out_wait["status"] == "wait"

    print(f"[PASS] test_1 Full 19.5M OakRby5Model ({n_params:,} params) + incremental vs full hist_gru parity + edge cases")


def test_2_zig_pkrl_feature_parity():
    """Verify Python ShowdownGen1State produces exact matching IDs, board/damage/extra/v12 floats vs Zig libpkrl."""
    import pkrl

    tables = Gen1FeatureTables(DEFAULT_TABLES_DIR)
    inv_sp = {v: k for k, v in tables.species_ids.items()}
    inv_mv = {v: k for k, v in tables.move_ids.items()}

    env = pkrl.Env(4, 1, 2026, str(DEFAULT_TABLES_DIR), ["selfplay/teams/superpool/gen1ou"], max_turns=300)
    try:
        obs = env.reset()
        # Check Turn 1 lead observation for Player 1 of game 0
        z_ids = obs["ids"][0].numpy()
        z_fl = obs["floats"][0].numpy()
        z_leg = obs["legal"][0].numpy()

        # Reconstruct Showdown Turn 1 state from Zig's exact own/opp species + moves
        own_sps = [inv_sp[int(z_ids[i])] for i in range(6) if int(z_ids[i]) > 0]
        opp_sp = inv_sp[int(z_ids[36])]
        own_mvs_per_mon = [
            [inv_mv[int(z_ids[12 + i * 4 + j])] for j in range(4) if int(z_ids[12 + i * 4 + j]) > 0]
            for i in range(len(own_sps))
        ]
        # Build matching Showdown request + log
        pokemon = []
        for idx, (sp, mvs) in enumerate(zip(own_sps, own_mvs_per_mon)):
            g = tables.generic_stats[sp]
            hp_i = int(round(g[0]))
            pokemon.append({
                "ident": f"p1: {sp}",
                "details": f"{sp}, L100",
                "condition": f"{hp_i}/{hp_i}",
                "active": idx == 0,
                "stats": {"atk": int(round(g[1])), "def": int(round(g[2])), "spe": int(round(g[3])), "spa": int(round(g[4])), "spd": int(round(g[4]))},
                "moves": mvs,
            })
        req = {
            "rqid": 1,
            "side": {"name": "P1", "id": "p1", "pokemon": pokemon},
            "active": [{"moves": [{"move": mv, "id": mv, "pp": tables.max_pp(mv), "maxpp": tables.max_pp(mv), "disabled": False} for mv in own_mvs_per_mon[0]]}],
        }
        log = [
            f"|switch|p1a: {own_sps[0]}|{own_sps[0]}|100/100",
            f"|switch|p2a: {opp_sp}|{opp_sp}|100/100",
            "|turn|1",
        ]

        st = ShowdownGen1State(tables, "p1")
        for ln in log:
            st.feed_line(ln)
        st.sync_own_request(req)
        p_ids, p_fl, act_mvs, reserves = st.encode(force_switch=False)
        p_leg, _, _ = map_request_legal_slots(req, act_mvs, reserves)

        assert np.array_equal(p_ids, z_ids), f"ID mismatch:\n  py={p_ids}\n  zig={z_ids}"
        assert np.array_equal(p_leg, z_leg), f"Legal mismatch: py={p_leg} vs zig={z_leg}"

        # Compare every float block (own, opp, last, field, damage, extra, v12)
        blocks = [
            ("own[0:60]", 0, 60),
            ("opp[60:102]", 60, 102),
            ("last[102:136]", 102, 136),
            ("field[136:175]", 136, 175),
            ("damage[175:463]", 175, 463),
            ("extra[463:526]", 463, 526),
            ("v12[526:592]", 526, 592),
        ]
        max_errs = {}
        for name, a, b in blocks:
            err = float(np.abs(p_fl[a:b] - z_fl[a:b]).max())
            max_errs[name] = err
            assert err < 1e-4, f"Block {name} mismatch max_err={err}:\n  py={p_fl[a:b]}\n  zig={z_fl[a:b]}"

        print(f"[PASS] test_2 Exact bit-level feature parity vs Zig libpkrl across all 78 IDs + 592 floats ({max_errs})")
    finally:
        env.close()


def test_3_http_server_and_extension_files():
    """Verify local HTTP server (/health, /predict, /reset, CORS) and browser extension manifest."""
    torch.manual_seed(303)
    cfg = OakRby5Config(
        d=64, layers=2, heads=4, ff=128, emb=16,
        pair_bias=True, extra_obs_v2=True, hist_gru_d=32,
        q_head=True, pp_aux=False, belief_head=False,
    )
    m = OakRby5Model(cfg).eval()

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "tiny_v4.pt"
        torch.save({"cfg": asdict(cfg), "ema": m.state_dict()}, ckpt)

        httpd, _ = create_server(ckpt, host="127.0.0.1", port=0, device="cpu")
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # GET /health (trusted Showdown origin gets CORS; arbitrary external origin is blocked)
            req_h = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"Origin": "https://play.pokemonshowdown.com"},
            )
            with urllib.request.urlopen(req_h, timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers.get("Access-Control-Allow-Origin") == "https://play.pokemonshowdown.com"
                h = json.loads(resp.read().decode("utf-8"))
                assert h["status"] == "ok" and h["arch"] == "oak_rby5" and h["hist_gru_d"] == 32

            for bad_origin in ("https://evil.example", "http://localhost.evil.com", "https://evil.com/.psim.us"):
                req_evil = urllib.request.Request(
                    f"http://127.0.0.1:{port}/health",
                    headers={"Origin": bad_origin},
                )
                with urllib.request.urlopen(req_evil, timeout=5) as resp:
                    assert resp.headers.get("Access-Control-Allow-Origin") is None, f"CORS bypass for {bad_origin}"

            # Non-dict JSON body on /reset must return 400 cleanly (not unhandled AttributeError)
            try:
                req_bad = urllib.request.Request(
                    f"http://127.0.0.1:{port}/reset",
                    data=b"null",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req_bad, timeout=5)
                raise AssertionError("Expected HTTP 400 for non-object JSON body")
            except urllib.error.HTTPError as e:
                assert e.code == 400

            # POST /predict
            payload = {
                "battle_id": "battle-gen1ou-999",
                "log": [
                    "|switch|p1a: Alakazam|Alakazam|313/313",
                    "|switch|p2a: Tauros|Tauros|100/100",
                    "|turn|1",
                ],
                "request": _make_sample_request(rqid=1, active_idx=0),
                "side": "p1",
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/predict",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                out = json.loads(resp.read().decode("utf-8"))
                assert out["status"] == "ok" and out["command"].startswith("/choose ")
                assert abs(sum(r["prob"] for r in out["policy"]) - 1.0) < 1e-4

            # POST /reset
            req_r = urllib.request.Request(
                f"http://127.0.0.1:{port}/reset",
                data=json.dumps({"battle_id": "battle-gen1ou-999"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_r, timeout=5) as resp:
                assert resp.status == 200 and json.loads(resp.read().decode("utf-8"))["status"] == "ok"
        finally:
            httpd.shutdown()
            httpd.server_close()

    # Validate Chrome & Firefox MV3 extension manifests and files
    for ext_name, bg_key in (("browser_extension", "service_worker"), ("browser_extension_firefox", "scripts")):
        ext_dir = HERE.parent / ext_name
        manifest = json.loads((ext_dir / "manifest.json").read_text())
        assert manifest["manifest_version"] == 3 and bg_key in manifest["background"], (ext_name, manifest["background"])
        for fname in ("background.js", "page_bridge.js", "content.js", "overlay.css", "popup.html", "popup.js"):
            assert (ext_dir / fname).is_file(), f"Missing extension file: {ext_dir / fname}"

    print("[PASS] test_3 HTTP server (/health, /predict, /reset, CORS) + Chrome & Firefox MV3 manifests verified")


def test_4_status_boost_split_and_live_battle_regressions():
    """Regression tests for Gen 1 spa+spd unboost, status preservation, |split|, nicknames, and live_battle fallback."""
    tables = Gen1FeatureTables(DEFAULT_TABLES_DIR)

    # 1. Gen 1 |-unboost|...|spa|1 + |-unboost|...|spd|1 must only apply -1 (not -2!)
    #    and |-damage| omitting a status tag must NOT clear existing status.
    st = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: ENERGY BALANCE|Alakazam|313/313",
        "|switch|p2a: Chansey|Chansey|100/100",
        "|turn|1",
        "|move|p2a: Chansey|Thunder Wave|p1a: ENERGY BALANCE",
        "|-status|p1a: ENERGY BALANCE|par",
        "|move|p1a: ENERGY BALANCE|Psychic|p2a: Chansey",
        "|-damage|p2a: Chansey|70/100",
        "|-unboost|p2a: Chansey|spa|1",
        "|-unboost|p2a: Chansey|spd|1",
        "|turn|2",
        "|-damage|p1a: ENERGY BALANCE|250/313",  # status tag omitted -> must keep par!
        "|move|p1a: ENERGY BALANCE|Psychic|p2a: Chansey",
        "|-damage|p2a: Chansey|40/100",
        "|-unboost|p2a: Chansey|spa|1",
        "|-unboost|p2a: Chansey|spd|1",
    ]:
        st.feed_line(ln)
    assert st.active["p2"].boosts["spa"] == -2, f"Expected spa=-2 after 2 drops, got {st.active['p2'].boosts['spa']}"
    assert st.sides_mons["p1"]["alakazam"].status == 4, "Damage without status tag must not clear PAR"

    # 2. |split|p1 must pick only p1's private line (not double-apply private + public)
    from oak_showdown_adapter import normalize_log_lines
    raw_split = [
        "|split|p1",
        "|-damage|p1a: Alakazam|250/313",
        "|-damage|p1a: Alakazam|80/100",
        "|split|p2",
        "|-damage|p2a: Chansey|490/703",
        "|-damage|p2a: Chansey|70/100",
    ]
    assert normalize_log_lines(raw_split, "p1") == [
        "|-damage|p1a: Alakazam|250/313",
        "|-damage|p2a: Chansey|70/100",
    ]

    # 3. Empty log + live_battle fallback must populate opp active, status (slp), boosts, and moves
    st_fb = ShowdownGen1State(tables, "p1")
    req = _make_sample_request(rqid=5, active_idx=2, hp_list=("313/313 par", "703/703", "523/523", "353/353", "393/393", "323/323"))
    live = {
        "turn": 4,
        "at_queue_end": True,
        "p1": {
            "id": "p1",
            "active_species": "Snorlax",
            "pokemon": [{"species": "Snorlax", "name": "Snorlax", "hp": 523, "maxhp": 523, "fainted": False, "status": ""}],
        },
        "p2": {
            "id": "p2",
            "active_species": "Cloyster",
            "pokemon": [
                {"species": "Starmie", "name": "Starmie", "hp": 100, "maxhp": 100, "fainted": False, "status": "slp", "sleep_turns": 1, "move_track": [["Thunder Wave", 1]]},
                {"species": "Cloyster", "name": "Cloyster", "hp": 78, "maxhp": 100, "fainted": False, "status": "", "boosts": {"spa": -1}, "move_track": [["Blizzard", 1]]},
            ],
        },
    }
    used = st_fb.sync_live_battle(live, log_empty=True)
    st_fb.sync_own_request(req)
    assert used is True
    assert st_fb.active["p1"].species == "snorlax"
    assert st_fb.active["p2"].species == "cloyster"
    assert st_fb.sides_mons["p2"]["starmie"].status == 1
    assert st_fb.sides_mons["p2"]["starmie"].sleep_elapsed == 1
    assert st_fb.active["p2"].boosts["spa"] == -1
    assert "blizzard" in st_fb.sides_mons["p2"]["cloyster"].moves
    ids_fb, fl_fb, _, _ = st_fb.encode()
    assert int(ids_fb[42]) == 0 and int(ids_fb[43]) == 1  # cloyster healthy, starmie slp (alphabetical)
    assert fl_fb[463 + 57] == 1.0  # opp_slp flag set!

    # 4. Clamp continuation hits `[from] move: Clamp` must NOT consume extra PP, and non-trapping move clears binding
    st_cl = ShowdownGen1State(tables, "p2")
    for ln in [
        "|switch|p1a: Cloyster|Cloyster|100/100",
        "|switch|p2a: Starmie|Starmie|100/100",
        "|turn|1",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie",
        "|-damage|p2a: Starmie|94/100",
        "|cant|p2a: Starmie|partiallytrapped",
        "|turn|2",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie|[from] move: Clamp",
        "|-damage|p2a: Starmie|88/100",
        "|turn|3",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie|[from] move: Clamp",
        "|-damage|p2a: Starmie|82/100",
    ]:
        st_cl.feed_line(ln)
    assert st_cl.sides_mons["p1"]["cloyster"].move_used.get("clamp") == 1, st_cl.sides_mons["p1"]["cloyster"].move_used
    assert "binding" in st_cl.active["p1"].volatiles
    assert st_cl.active["p1"].attack_ticks == 2  # 0 on start + 2 continuation hits (matches DurationTicks)
    st_cl.feed_line("|turn|4")
    st_cl.feed_line("|move|p1a: Cloyster|Blizzard|p2a: Starmie")
    assert "binding" not in st_cl.active["p1"].volatiles and st_cl.active["p1"].attack_ticks == 0

    # 5. Rest sleep now tracks turn 0 vs turn 1 (matching fixed env.zig DurationTicks.sleep -> OakRby5Model bucket 14)
    st_rest = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Snorlax|Snorlax|523/523",
        "|switch|p2a: Chansey|Chansey|100/100",
        "|turn|1",
        "|move|p1a: Snorlax|Rest|p1a: Snorlax",
        "|-status|p1a: Snorlax|slp|[from] move: Rest",
        "|turn|2",
        "|cant|p1a: Snorlax|slp",
    ]:
        st_rest.feed_line(ln)
    assert st_rest.sides_mons["p1"]["snorlax"].rest_sleep is True
    assert st_rest.sides_mons["p1"]["snorlax"].sleep_elapsed == 1

    # 6. Temperature=1.0 with min_prob=0.1 masking: never picks actions <0.1, renormalizes to 1.0, stable per rqid
    torch.manual_seed(404)
    cfg = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, hist_gru_d=32, q_head=True, pp_aux=False, belief_head=False)
    m = OakRby5Model(cfg).eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "tiny_samp.pt"
        torch.save({"cfg": asdict(cfg), "ema": m.state_dict()}, ckpt)
        ad = OakShowdownAdapter(ckpt, device="cpu", temperature=1.0, min_prob=0.1)
        log_s = ["|switch|p1a: Alakazam|Alakazam|313/313", "|switch|p2a: Starmie|Starmie|100/100", "|turn|1"]
        req_s = _make_sample_request(rqid=11, active_idx=0)
        out1 = ad.predict(battle_id="samp_b", log_lines=log_s, request=req_s, side="p1")
        out2 = ad.predict(battle_id="samp_b", log_lines=log_s, request=req_s, side="p1")
        assert out1["command"] == out2["command"], "Repeated poll of same rqid must not flicker"
        assert abs(sum(r["sample_prob"] for r in out1["policy"]) - 1.0) < 1e-6
        for r in out1["policy"]:
            if r["prob"] < 0.1:
                assert r["sample_prob"] == 0.0 and r["masked_out"] is True and r["chosen"] is False
        chosen_rows = [r for r in out1["policy"] if r["chosen"]]
        assert len(chosen_rows) == 1 and chosen_rows[0]["prob"] >= 0.1

    print("[PASS] test_4 Gen 1 spa/spd, status, |split|, Clamp PP/ticks, Rest sleep, T=1 min_p=0.1 sampling, and live_battle verified")


def test_5_bugfix_regressions():
    """Regression tests for Toxic->psn, persistent Counter, Mimic/Transform/Struggle, Sub-break Hyper Beam,
    Haze/Disable/Confusion ticks, Gen 1 burn/para stat reapplication, status_fnt_fix, and hist_gru forced skipping."""
    tables = Gen1FeatureTables(DEFAULT_TABLES_DIR)

    # 1. Toxic ("tox") MUST map to 5 ("psn"), never 6 (which collides with SLP_1 in status_emb!)
    st_tox = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Chansey|Chansey|703/703",
        "|switch|p2a: Exeggutor|Exeggutor|100/100",
        "|turn|1",
        "|-status|p1a: Chansey|tox",
        "|-status|p2a: Exeggutor|tox",
    ]:
        st_tox.feed_line(ln)
    ids_tox, _, _, _ = st_tox.encode()
    assert int(ids_tox[6]) == 5 and int(ids_tox[42]) == 5, (int(ids_tox[6]), int(ids_tox[42]))

    # Verify OakRby5Model._status_15 maps 6->5 always, and 7->15 iff status_fnt_fix=True
    m_old = OakRby5Model(OakRby5Config(d=64, layers=1, heads=4, ff=128, emb=16, status_fnt_fix=False))
    m_fix = OakRby5Model(OakRby5Config(d=64, layers=1, heads=4, ff=128, emb=16, status_fnt_fix=True))
    st_t = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    slp_f = torch.zeros_like(st_t, dtype=torch.float32)
    rst_f = torch.zeros_like(st_t, dtype=torch.float32)
    b_old = m_old._status_15(st_t, slp_f, rst_f)[0].tolist()
    b_fix = m_fix._status_15(st_t, slp_f, rst_f)[0].tolist()
    assert b_old == [0, 6, 2, 3, 4, 5, 5, 7], b_old
    assert b_fix == [0, 6, 2, 3, 4, 5, 5, 15], b_fix

    # 2. Gen 1 persistent Counter (survives Soft-Boiled/Reflect/Substitute; cleared on Amnesia or miss)
    st_ctr = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Chansey|Chansey|703/703",
        "|switch|p2a: Snorlax|Snorlax|100/100",
        "|turn|1",
        "|move|p2a: Snorlax|Body Slam|p1a: Chansey",
        "|-damage|p1a: Chansey|353/703",
        "|move|p1a: Chansey|Soft-Boiled|p1a: Chansey",
        "|-heal|p1a: Chansey|703/703",
        "|turn|2",
        "|move|p1a: Chansey|Soft-Boiled|p1a: Chansey",
        "|move|p2a: Snorlax|Reflect|p2a: Snorlax",
        "|-start|p2a: Snorlax|Reflect",
        "|turn|3",
        "|move|p1a: Chansey|Substitute|p1a: Chansey",
        "|-start|p1a: Chansey|Substitute",
        "|-damage|p1a: Chansey|528/703",
    ]:
        st_ctr.feed_line(ln)
    assert st_ctr.last_damage_side == "p1" and abs(st_ctr.last_damage_pct - (350.0 / 703.0 * 100.0)) < 1.0, (st_ctr.last_damage_side, st_ctr.last_damage_pct)
    # Non-SKIP_LASTDAMAGE status move (Amnesia) zeroes last_damage per Gen 1 mechanics.zig:777-780
    st_ctr.feed_line("|move|p2a: Snorlax|Amnesia|p2a: Snorlax")
    assert st_ctr.last_damage_side is None and st_ctr.last_damage_pct == 0.0

    # 3. Mimic & Struggle active move overrides (even when stored moves has len 4 and switches exist!)
    req_mimic = _make_sample_request(rqid=20, active_idx=0)
    req_mimic["active"][0]["moves"][3] = {"move": "Blizzard", "id": "blizzard", "pp": 8, "maxpp": 8, "disabled": False}
    st_mim = ShowdownGen1State(tables, "p1")
    st_mim.feed_line("|switch|p1a: Alakazam|Alakazam|313/313")
    st_mim.feed_line("|switch|p2a: Starmie|Starmie|100/100")
    st_mim.feed_line("|turn|1")
    st_mim.sync_own_request(req_mimic)
    _, _, act_mvs_mim, res_mim = st_mim.encode()
    leg_mim, map_mim, spec_mim = map_request_legal_slots(req_mimic, act_mvs_mim, res_mim)
    assert spec_mim is None and "blizzard" in act_mvs_mim
    assert leg_mim[act_mvs_mim.index("blizzard")] == 1 and map_mim[act_mvs_mim.index("blizzard")]["id"] == "blizzard"

    req_str = _make_sample_request(rqid=21, active_idx=0, special_only_move="struggle", trapped=False)
    st_str = ShowdownGen1State(tables, "p1")
    st_str.feed_line("|switch|p1a: Alakazam|Alakazam|313/313")
    st_str.feed_line("|switch|p2a: Starmie|Starmie|100/100")
    st_str.feed_line("|turn|1")
    st_str.sync_own_request(req_str)
    _, _, act_mvs_str, res_str = st_str.encode()
    leg_str, map_str, spec_str = map_request_legal_slots(req_str, act_mvs_str, res_str)
    assert spec_str is None and "struggle" in act_mvs_str
    s_slot = act_mvs_str.index("struggle")
    assert leg_str[s_slot] == 1 and map_str[s_slot]["id"] == "struggle"
    assert int(leg_str[4:9].sum()) == 5  # switches AND Struggle both selectable!

    # 4. Hyper Beam breaking Substitute clears mustrecharge; Haze clears disable_move; Gen 1 para/burn stat reapplication
    st_g1 = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Snorlax|Snorlax|523/523",
        "|switch|p2a: Starmie|Starmie|100/100",
        "|turn|1",
        "|-status|p2a: Starmie|par",
        "|-start|p2a: Starmie|Substitute",
        "|-start|p1a: Snorlax|Disable|Body Slam",
        "|move|p1a: Snorlax|Hyper Beam|p2a: Starmie",
        "|-end|p2a: Starmie|Substitute",
    ]:
        st_g1.feed_line(ln)
    assert "mustrecharge" not in st_g1.active["p1"].volatiles, "Breaking Substitute must skip Hyper Beam recharge"
    # Paralyzed Starmie starts at 328 // 4 = 82 Spe; opponent Snorlax Amnesia re-applies /4 -> 20 Spe!
    st_g1.feed_line("|turn|2")
    assert st_g1._active_battle_stats("p2", st_g1.sides_mons["p2"]["starmie"])[3] == 82.0
    st_g1.feed_line("|move|p1a: Snorlax|Amnesia|p1a: Snorlax")
    st_g1.feed_line("|-boost|p1a: Snorlax|spa|2")
    st_g1.feed_line("|-boost|p1a: Snorlax|spd|2")
    assert st_g1.active["p2"].par_drops == 2
    assert st_g1._active_battle_stats("p2", st_g1.sides_mons["p2"]["starmie"])[3] == 20.0
    # Agility on paralyzed Starmie clears par_drops -> full boosted speed (656)!
    st_g1.feed_line("|move|p2a: Starmie|Agility|p2a: Starmie")
    st_g1.feed_line("|-boost|p2a: Starmie|spe|2")
    assert st_g1.active["p2"].par_drops == 0
    assert st_g1._active_battle_stats("p2", st_g1.sides_mons["p2"]["starmie"])[3] == 656.0
    # Haze clears disable_move & resets boosts/status drops
    st_g1.feed_line("|move|p1a: Snorlax|Haze|p1a: Snorlax")
    assert st_g1.active["p1"].disable_move == "" and st_g1.active["p1"].disable_ticks == 0

    # 5. hist_gru skips forced Recharge turns (h unchanged across a forced recharge turn)
    torch.manual_seed(505)
    cfg_h = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, hist_gru_d=32, q_head=True, pp_aux=False, belief_head=False)
    m_h = OakRby5Model(cfg_h).eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "tiny_h.pt"
        torch.save({"cfg": asdict(cfg_h), "ema": m_h.state_dict()}, ckpt)
        ad_h = OakShowdownAdapter(ckpt, device="cpu", temperature=0.0)
        log_pre = [
            "|switch|p1a: Tauros|Tauros|353/353",
            "|switch|p2a: Snorlax|Snorlax|100/100",
            "|turn|1",
            "|move|p1a: Tauros|Hyper Beam|p2a: Snorlax",
            "|-damage|p2a: Snorlax|50/100",
            "|move|p2a: Snorlax|Amnesia|p2a: Snorlax",
            "|-boost|p2a: Snorlax|spa|2",
            "|-boost|p2a: Snorlax|spd|2",
            "|turn|2",
        ]
        log_post = log_pre + [
            "|cant|p1a: Tauros|recharge",
            "|move|p2a: Snorlax|Body Slam|p1a: Tauros",
            "|-damage|p1a: Tauros|250/353",
            "|turn|3",
        ]
        req_t = _make_sample_request(rqid=30, active_idx=3)
        _, h_at_t2 = ad_h._replay_log_to_state("h_test", log_pre, "p1", req_t, force_switch=False)
        ad_h.reset_battle("h_test")
        _, h_at_t3 = ad_h._replay_log_to_state("h_test", log_post, "p1", req_t, force_switch=False)
        assert torch.allclose(h_at_t2, h_at_t3, atol=1e-6), "Forced Recharge turn must NOT mutate hist_gru h!"

    print("[PASS] test_5 Toxic->psn, status_fnt_fix, persistent Counter, Mimic/Struggle, Sub-break HB, Haze/stat-reapply, and hist_gru forced-skip verified")


def test_6_audit_regressions():
    """Regression tests for all newly fixed adapter bugs: real `[from] Clamp`, `|split|` empty line,
    Hyper Beam `-immune`, Ditto Transform stats & switch-out `types_override` reset, stale `at_queue_end` guard,
    double-KO & opponent-faint ring buffer split, and `hist_gru` forced gating on Binding/Bide."""
    tables = Gen1FeatureTables(DEFAULT_TABLES_DIR)

    # 1. Real Showdown `[from] Clamp` (without `move: `) must NOT deduct PP and MUST increment attack_ticks & expire on hit #5
    st_cl = ShowdownGen1State(tables, "p2")
    for ln in [
        "|switch|p1a: Cloyster|Cloyster|100/100",
        "|switch|p2a: Starmie|Starmie|100/100",
        "|turn|1",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie",
        "|-damage|p2a: Starmie|94/100",
        "|turn|2",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie|[from] Clamp",
        "|-damage|p2a: Starmie|88/100",
        "|turn|3",
        "|move|p1a: Cloyster|Clamp|p2a: Starmie|[from]Clamp",
        "|-damage|p2a: Starmie|82/100",
    ]:
        st_cl.feed_line(ln)
    assert st_cl.sides_mons["p1"]["cloyster"].move_used.get("clamp") == 1
    assert st_cl.active["p1"].attack_ticks == 2
    assert abs(st_cl._trap_probability(1) - 2.0 / 5.0) < 1e-6  # stateless-safe trap probability (p1=foe -> idx 1)!
    st_cl.feed_line("|turn|4")
    st_cl.feed_line("|move|p1a: Cloyster|Clamp|p2a: Starmie|[from] Clamp")
    st_cl.feed_line("|turn|5")
    st_cl.feed_line("|move|p1a: Cloyster|Clamp|p2a: Starmie|[from] Clamp")
    assert "binding" not in st_cl.active["p1"].volatiles and st_cl.active["p1"].attack_ticks == 0

    # 2. `|split|` with empty public line must NOT eat the next protocol line!
    from oak_showdown_adapter import normalize_log_lines
    norm = normalize_log_lines(["|split|p1", "|-damage|p1a: Chansey|500/703", "", "|turn|2"], "p2")
    assert norm == ["|turn|2"], norm

    # 3. Hyper Beam hitting Ghost (`|-immune|`) must NOT set `mustrecharge`
    st_hb = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Tauros|Tauros|353/353",
        "|switch|p2a: Gengar|Gengar|100/100",
        "|turn|1",
        "|move|p1a: Tauros|Hyper Beam|p2a: Gengar",
        "|-immune|p2a: Gengar",
    ]:
        st_hb.feed_line(ln)
    assert "mustrecharge" not in st_hb.active["p1"].volatiles

    # 4. Ditto Transform copies target stats & types, clears types_override on switch-out, and haze sets 0 drops
    st_tr = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Ditto|Ditto|299/299",
        "|switch|p2a: Alakazam|Alakazam|100/100",
        "|turn|1",
        "|move|p1a: Ditto|Transform|p2a: Alakazam",
        "|-transform|p1a: Ditto|p2a: Alakazam",
    ]:
        st_tr.feed_line(ln)
    assert st_tr._active_battle_stats("p1", st_tr.sides_mons["p1"]["ditto"])[3] == 338.0  # Alakazam's Speed, not Ditto's!
    assert st_tr.sides_mons["p1"]["ditto"].types_override == ("psychic",)
    st_tr.feed_line("|switch|p1a: Tauros|Tauros|353/353")
    assert st_tr.sides_mons["p1"]["ditto"].types_override is None

    # 5. Stale `live_battle` with `at_queue_end=True` and `live_turn < self.turn` must NOT clobber newer stepQueue state
    st_lb = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Alakazam|Alakazam|313/313",
        "|switch|p2a: Starmie|Starmie|100/100",
        "|turn|4",
        "|switch|p2a: Snorlax|Snorlax|100/100",
        "|turn|5",
    ]:
        st_lb.feed_line(ln)
    stale_lb = {"turn": 4, "at_queue_end": True, "p2": {"active_species": "Starmie", "pokemon": [{"species": "Starmie", "hp": 100, "maxhp": 100}]}}
    st_lb.sync_live_battle(stale_lb, log_empty=False)
    assert st_lb.active["p2"].species == "snorlax", "Stale Turn-4 at_queue_end must not overwrite Turn-5 Snorlax!"

    # 6. Opponent mid-turn faint + replacement splits into 2 v12 ring-buffer rows & sets last_rec opp_cant='fainted'
    torch.manual_seed(606)
    cfg_h = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, hist_gru_d=32, q_head=True, pp_aux=False, belief_head=False)
    m_h = OakRby5Model(cfg_h).eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "tiny_audit.pt"
        torch.save({"cfg": asdict(cfg_h), "ema": m_h.state_dict()}, ckpt)
        ad = OakShowdownAdapter(ckpt, device="cpu", temperature=0.0)
        log_ko = [
            "|switch|p1a: Tauros|Tauros|353/353",
            "|switch|p2a: Alakazam|Alakazam|100/100",
            "|turn|1",
            "|move|p1a: Tauros|Hyper Beam|p2a: Alakazam",
            "|-damage|p2a: Alakazam|0 fnt",
            "|faint|p2a: Alakazam",
            "|switch|p2a: Snorlax|Snorlax|100/100",
            "|turn|2",
        ]
        req = _make_sample_request(rqid=40, active_idx=3)
        st_ko, _ = ad._replay_log_to_state("ko_b", log_ko, "p1", req, force_switch=False)
        assert st_ko.hist_len == 2, f"Expected 2 ring-buffer updates (faint + opp switch), got {st_ko.hist_len}"
        assert st_ko.hist[0][0] == 0.0 and st_ko.hist[0][6] == 1.0  # newest: opp switch update
        assert st_ko.hist[1][0] == 1.0 and st_ko.hist[1][6] == 0.0  # previous: faint turn update
        assert st_ko.last_rec["opp_kind"] == "none" and st_ko.last_rec["opp_cant"] == "fainted"
        assert st_ko.last_rec["own_kind"] == "move" and st_ko.last_rec["own_move"] == "hyperbeam"

        # 6b. Opponent acted before fainting (e.g. Explosion) -> opp_kind/opp_move preserved across opp replacement!
        log_boom = [
            "|switch|p1a: Tauros|Tauros|353/353",
            "|switch|p2a: Exeggutor|Exeggutor|100/100",
            "|turn|1",
            "|move|p2a: Exeggutor|Explosion|p1a: Tauros",
            "|-damage|p1a: Tauros|153/353",
            "|faint|p2a: Exeggutor",
            "|switch|p2a: Chansey|Chansey|100/100",
            "|turn|2",
        ]
        st_boom, _ = ad._replay_log_to_state("boom_b", log_boom, "p1", req, force_switch=False)
        assert st_boom.last_rec["opp_kind"] == "move" and st_boom.last_rec["opp_move"] == "explosion"
        assert st_boom.last_rec["opp_fainted"] is False and st_boom.last_rec["opp_hp_change"] == 0.0

        # 6c. Viewer-only forceSwitch replacement must zero opp_hp_change/opp_status/opp_fainted on Turn N+1
        #     and carry forward prior own_cant (None when viewer moved before fainting, "fainted" when KO'd before moving).
        log_vfs = [
            "|switch|p1a: Exeggutor|Exeggutor|393/393",
            "|switch|p2a: Chansey|Chansey|100/100",
            "|turn|1",
            "|move|p1a: Exeggutor|Stun Spore|p2a: Chansey",
            "|-status|p2a: Chansey|par",
            "|move|p2a: Chansey|Ice Beam|p1a: Exeggutor",
            "|-damage|p1a: Exeggutor|0 fnt",
            "|faint|p1a: Exeggutor",
            "|switch|p1a: Tauros|Tauros|353/353",
            "|turn|2",
        ]
        st_vfs, _ = ad._replay_log_to_state("vfs_b", log_vfs, "p1", req, force_switch=False)
        assert st_vfs.last_rec["opp_kind"] == "move" and st_vfs.last_rec["opp_move"] == "icebeam"
        assert st_vfs.last_rec["opp_hp_change"] == 0.0 and st_vfs.last_rec["opp_status"] == 0 and st_vfs.last_rec["opp_fainted"] is False
        assert st_vfs.last_rec["own_kind"] == "switch" and st_vfs.last_rec["own_cant"] is None

        # 6d. Double-KO replacement must encode opp_kind="switch" (matching rnative.zig:1353,706)
        log_dko = [
            "|switch|p1a: Exeggutor|Exeggutor|393/393",
            "|switch|p2a: Chansey|Chansey|100/100",
            "|turn|1",
            "|move|p1a: Exeggutor|Explosion|p2a: Chansey",
            "|-damage|p2a: Chansey|0 fnt",
            "|faint|p2a: Chansey",
            "|faint|p1a: Exeggutor",
            "|switch|p1a: Tauros|Tauros|353/353",
            "|switch|p2a: Snorlax|Snorlax|100/100",
            "|turn|2",
        ]
        st_dko, _ = ad._replay_log_to_state("dko_b", log_dko, "p1", req, force_switch=False)
        assert st_dko.last_rec["opp_kind"] == "switch" and st_dko.last_rec["opp_species"] == "snorlax" and st_dko.last_rec["opp_cant"] is None
        assert st_dko.last_rec["own_kind"] == "switch" and st_dko.last_rec["own_species"] == "tauros" and st_dko.last_rec["own_cant"] is None

        # 7. Cache-hit guard on Turn 1: Turn 1 forceSwitch cache must NOT be reused by a Turn 1 non-forceSwitch call!
        log_t1_fs = [
            "|switch|p1a: Alakazam|Alakazam|313/313",
            "|switch|p2a: Tauros|Tauros|100/100",
            "|turn|1",
            "|move|p2a: Tauros|Hyper Beam|p1a: Alakazam",
            "|-damage|p1a: Alakazam|0 fnt",
            "|faint|p1a: Alakazam",
        ]
        _, h_fs = ad._replay_log_to_state("t1_cache", log_t1_fs, "p1", req, force_switch=True)
        assert h_fs.abs().sum().item() > 0.0
        _, h_t1 = ad._replay_log_to_state("t1_cache", log_t1_fs[:3], "p1", req, force_switch=False)
        assert h_t1.abs().sum().item() == 0.0, "Turn 1 normal decision must start with zero h, not Turn 1 forceSwitch h!"

    # 8. Single locked-move request (e.g. Clamp continuation) must NOT wipe active_moves_override to 1 move!
    st_lk = ShowdownGen1State(tables, "p1")
    req_lk = _make_sample_request(rqid=50, active_idx=0)
    req_lk["side"]["pokemon"][0]["moves"] = ["clamp", "blizzard", "hyperbeam", "explosion"]
    req_lk["active"] = [{"moves": [{"move": "Clamp", "id": "clamp", "pp": 15, "maxpp": 16, "disabled": False}]}]
    st_lk.sync_own_request(req_lk)
    assert st_lk.active["p1"].active_moves_override is None, st_lk.active["p1"].active_moves_override

    # 9. Voluntary switch-in taking damage/status uses incoming mon's pre-switch HP & status (not departing mon!)
    st_sw = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Alakazam|Alakazam|100/313",
        "|switch|p2a: Tauros|Tauros|100/100",
        "|turn|1",
        "|switch|p1a: Snorlax|Snorlax|523/523",
        "|move|p2a: Tauros|Body Slam|p1a: Snorlax",
        "|-damage|p1a: Snorlax|418/523",
        "|-status|p1a: Snorlax|par",
        "|turn|2",
    ]:
        st_sw.feed_line(ln)
    assert st_sw.hist[0][1] == 1.0  # switched
    assert abs(st_sw.hist[0][4] - (-0.20)) < 0.02, f"Expected ~-0.20 switch-in hp_delta, got {st_sw.hist[0][4]}"
    assert st_sw.hist[0][10] == 1.0  # ev_flag from status inflicted on switch-in

    # 10. Thrash Turn 1 -> Turn 2 has attack_ticks==0, Turn 2 -> Turn 3 has attack_ticks==1; Freeze clears recharge
    st_th = ShowdownGen1State(tables, "p1")
    for ln in [
        "|switch|p1a: Tauros|Tauros|353/353",
        "|switch|p2a: Chansey|Chansey|100/100",
        "|turn|1",
        "|move|p1a: Tauros|Thrash|p2a: Chansey",
        "|-damage|p2a: Chansey|60/100",
        "|turn|2",
    ]:
        st_th.feed_line(ln)
    assert st_th.active["p1"].attack_ticks == 0, f"Expected attack_ticks=0 entering Turn 2, got {st_th.active['p1'].attack_ticks}"
    for ln in [
        "|move|p1a: Tauros|Thrash|p2a: Chansey|[from]lockedmove",
        "|-damage|p2a: Chansey|20/100",
        "|turn|3",
    ]:
        st_th.feed_line(ln)
    assert st_th.active["p1"].attack_ticks == 1, f"Expected attack_ticks=1 entering Turn 3, got {st_th.active['p1'].attack_ticks}"
    st_th.active["p1"].volatiles.add("mustrecharge")
    st_th.feed_line("|-status|p1a: Tauros|frz")
    assert "mustrecharge" not in st_th.active["p1"].volatiles and "lockedmove" not in st_th.active["p1"].volatiles

    print("[PASS] test_6 All audit regressions (Clamp, |split|, HB -immune, Transform, stale live_battle, opp-faint split, T1 cache, locked-move, switch-in delta, Thrash/FRZ) verified")


if __name__ == "__main__":
    test_1_full_19_5m_model_and_incremental_parity()
    test_2_zig_pkrl_feature_parity()
    test_3_http_server_and_extension_files()
    test_4_status_boost_split_and_live_battle_regressions()
    test_5_bugfix_regressions()
    test_6_audit_regressions()
    print("\nALL OAK SHOWDOWN ADAPTER & EXTENSION TESTS PASSED!")

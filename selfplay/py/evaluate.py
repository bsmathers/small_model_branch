"""Games between two policies in the self-play environment (libpkrl), for evaluation during training and on demand.

Players:
    sp:PATH   a SelfPlayModel checkpoint (train_selfplay latest.pt / ema_*.pt, or a distill_selfplay checkpoint); its EMA
              weights when the file has them
    pv:PATH   a metamon.recurrent PolicyValueModel (the 1.3M family, e.g. weights_10000.pt), playing from the environment's
              native features: the exact input its training pipeline computes (rnative.zig, checked against Python)

Options, after the path (comma-separated): PLAYER@nomem,nolog,t=0.5
    nomem     the recurrent state is zeroed at every decision: the player keeps no memory (only the current input)
    nolog     the battle-log events are emptied: the self-play model then sees only the board (its "last turn" fields are
              not read either); the 1.3M models never read the log
    nodmg     the damage matrix (the floats after the board's 175) zeroed: how much a v2 model relies on it
    t=X       this player's sampling temperature (0: argmax), instead of --temperature
e.g. sp:RUN/ema_10300.pt@nomem vs sp:RUN/ema_10300.pt: how much the memory is worth.

Games are paired: games 2k and 2k+1 play the same two teams with the sides swapped, and the candidate plays P1 in even
pairs and P2 in odd ones. The score is the candidate's (win 1, tie 0.5); its standard error comes from the pairs' means.
Every evaluation with the same seed plays the same team pairs, so scores at different iterations compare directly.

    python evaluate.py sp:RUN/latest.pt pv:~/model_weights/weights_10000.pt --games 1000
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from model import Config, SelfPlayModel  # noqa: E402
from pkrl import Env  # noqa: E402
from cpus import available_cpus  # noqa: E402

# the 1.3M reference model (weights_10000.pt: the recurrent 1.3M model distilled from Exeggcute, then fine-tuned on the strong
# bots' play), versioned in the repository
REFERENCE = HERE.parent / "models" / "weights_10000.pt"

# the environment's row layout (env.zig flatten, rmodel.Input order) as the PolicyValueModel's input dicts
_ID_LAYOUT = (("own_species", (6,)), ("own_status", (6,)), ("own_moves", (6, 4)), ("opp_species", (6,)), ("opp_status", (6,)),
              ("opp_moves", (6, 4)), ("last_own_move", (1,)), ("last_opp_move", (1,)), ("last_own_species", (1,)),
              ("last_opp_species", (1,)), ("last_own_status", (1,)), ("last_opp_status", (1,)))
_FLOAT_LAYOUT = (("own", (6, 10)), ("opp", (6, 7)), ("last", (34,)), ("field", (39,)))


def _split(x: torch.Tensor, layout) -> dict:
    out, i = {}, 0
    for name, shape in layout:
        n = math.prod(shape)
        out[name] = x[:, i:i + n].reshape(x.shape[0], 1, *shape)
        i += n
    assert i == x.shape[1], (i, x.shape)
    return out


def load_selfplay(path: str, device):
    ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "cfg" in ck:
        cfg_d = ck["cfg"]
        state = ck.get("ema") or ck["model"]
        if cfg_d.get("arch") == "loxias":
            from loxias_model import LoxiasConfig, LoxiasModel
            m = LoxiasModel(LoxiasConfig(**cfg_d))
        elif cfg_d.get("arch") == "oak_rby5":
            from oak_rby5_model import OakRby5Config, OakRby5Model
            m = OakRby5Model(OakRby5Config(**cfg_d))
        elif cfg_d.get("arch") in ("oak_nano", "oak_perceiver"):
            from oak_tiny_models import OakTinyConfig, build_oak_tiny_model
            m = build_oak_tiny_model(OakTinyConfig(**cfg_d))
        else:
            m = SelfPlayModel(Config(**cfg_d))
    elif isinstance(ck, dict) and "ema" in ck:  # (train_selfplay latest.pt)
        a = ck.get("args", {})
        cfg = Config(d=a.get("width", 288), layers=a.get("layers", 7), ff=a.get("ff", 864))
        state = ck["ema"]
        m = SelfPlayModel(cfg)
    else:
        raise ValueError(f"{path}: not a SelfPlayModel/LoxiasModel checkpoint (no cfg)")
    m.load_state_dict(state)
    return m.to(device).eval()


class SelfPlayPlayer:
    def __init__(self, model: SelfPlayModel):
        self.model = model
        self.hist_d = int(getattr(model.cfg, "hist_gru_d", 0)) + int(getattr(model.cfg, "post_mem_d", 0))
        self.has_hist = self.hist_d > 0
        self.d = self.hist_d if self.has_hist else model.cfg.d
        is_modern = getattr(model.cfg, "arch", None) in ("loxias", "oak_rby5", "oak_nano", "oak_perceiver")
        self.stateless = is_modern and (not self.has_hist)
        self.needs_events = not is_modern

    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        with torch.autocast(o["floats"].device.type, dtype=torch.bfloat16, enabled=amp):
            if self.has_hist:
                logits, h_new = self.model(
                    o["ids"][rows], o["floats"][rows], o["legal"][rows],
                    policy_only=True, h_in=h, return_h=True,
                )
                return logits.float(), h_new.float()
            if self.stateless:
                logits, _ = self.model(o["ids"][rows], o["floats"][rows], o["legal"][rows], policy_only=True)
                return logits.float(), h
            logits, _, h_new = self.model.step(o["ids"][rows], o["floats"][rows], o["events"][rows], o["n_events"][rows], o["legal"][rows], h)
        return logits.float(), h_new.float()


class PolicyValuePlayer:
    def __init__(self, path: str, device):
        from metamon.recurrent.model import PolicyValueModel

        self.model = PolicyValueModel.from_state(torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)).to(device).eval()
        self.d = self.model.cfg.d

    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        ids = {k: v.long() for k, v in _split(o["ids"][rows], _ID_LAYOUT).items()}
        floats = _split(o["floats"][rows, :175].float(), _FLOAT_LAYOUT)  # (the board floats; not the damage matrix after them)
        with torch.autocast(o["floats"].device.type, dtype=torch.bfloat16, enabled=amp):
            tokens = self.model.observation_tokens(ids, floats)
            logits, _, h_new = self.model.step(tokens[:, 0], h)
        logits = logits.float().masked_fill(o["legal"][rows] == 0, float("-inf"))
        return logits, h_new.float()


class Ablated:
    """A player with its memory and/or its battle log removed, or its own temperature/topk (make_player's PLAYER@options)."""

    def __init__(self, player, nomem: bool = False, nolog: bool = False, temperature: float | None = None, nodmg: bool = False, nopostmem: bool = False, topk: int | None = None):
        self.player, self.nomem, self.nolog, self.temperature, self.nodmg, self.nopostmem, self.topk = player, nomem, nolog, temperature, nodmg, nopostmem, topk
        self.d = player.d
        self.has_hist = getattr(player, "has_hist", False)
        self.stateless = getattr(player, "stateless", False)
        self.needs_events = getattr(player, "needs_events", not self.stateless)
        m_cfg = getattr(getattr(player, "model", None), "cfg", None)
        self._pre_hist_d = int(getattr(m_cfg, "hist_gru_d", 0)) if m_cfg is not None else 0

    def attach(self, env, R: int, device) -> None:
        if hasattr(self.player, "attach"):
            self.player.attach(env, R, device)

    def pre_step(self, o: dict, valid: torch.Tensor, amp: bool) -> None:
        if hasattr(self.player, "pre_step"):
            self.player.pre_step(o, valid, amp)

    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        if self.nolog:
            o = dict(o)
            o["events"] = torch.zeros_like(o["events"])
            o["n_events"] = torch.zeros_like(o["n_events"])
        if self.nodmg:  # (the damage matrix zeroed: 288 floats after the 175 board floats)
            o = dict(o)
            o["floats"] = o["floats"].clone()
            o["floats"][:, 175:175 + 288] = 0
        if self.nomem:
            h = torch.zeros_like(h)
        elif self.nopostmem and h.shape[-1] > self._pre_hist_d:
            h = h.clone()
            h[:, self._pre_hist_d:] = 0
        return self.player(o, rows, h, amp)


def make_player(spec: str, device):
    base, _, opts = spec.partition("@")
    kind, _, path = base.partition(":")
    if kind == "sp":
        player = SelfPlayPlayer(load_selfplay(path, device))
    elif kind == "pv":
        player = PolicyValuePlayer(path, device)
    elif kind == "oak":
        from oak_rby5_player import OakRby5Player
        player = OakRby5Player(path, device)
    else:
        raise ValueError(f"player {spec!r}: expected sp:PATH, pv:PATH, or oak:PATH (optionally @nomem,nopostmem,nolog,t=X,topk=K)")
    if not opts:
        return player
    nomem = nolog = nodmg = nopostmem = False
    temperature = None
    topk = None
    for o in opts.split(","):
        if o == "nomem":
            nomem = True
        elif o == "nopostmem":
            nopostmem = True
        elif o == "nolog":
            nolog = True
        elif o == "nodmg":
            nodmg = True
        elif o.startswith("t="):
            temperature = float(o[2:])
        elif o.startswith("topk="):
            topk = int(o[5:])
        else:
            raise ValueError(f"player {spec!r}: unknown option {o!r} (nomem, nopostmem, nolog, nodmg, t=X, topk=K)")
    return Ablated(player, nomem=nomem, nolog=nolog, temperature=temperature, nodmg=nodmg, nopostmem=nopostmem, topk=topk)


@torch.no_grad()
def play(candidate, opponent, *, games: int, tables: str, teams, share_a: float = 0.5, shares=None, threads: int = 0, seed: int = 12345,
         temperature: float = 1.0, topk: int = 0, device=None, amp: bool | None = None, max_turns: int = 1000, lib: str | None = None) -> dict:
    """`games` paired games (rounded up to a multiple of 4); returns the candidate's score and its standard error."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = (device.type == "cuda") if amp is None else amp
    games = max(4, -(-games // 4) * 4)
    env = Env(games, threads or available_cpus(), seed, tables, teams, share_a=share_a, shares=shares, max_turns=max_turns, lib=lib)
    env.set_paired(True)
    cand_ev = getattr(candidate, "needs_events", not getattr(candidate, "stateless", False))
    opp_ev = getattr(opponent, "needs_events", not getattr(opponent, "stateless", False))
    need_events = bool(cand_ev or opp_ev or hasattr(candidate, "attach") or hasattr(opponent, "attach"))
    if not need_events:
        env.set_skip_events(True)
    t0 = time.time()
    try:
        obs = env.reset()
        R = env.rows
        game_of = torch.arange(R, device=device) // 2
        player_of = torch.arange(R, device=device) % 2
        cand_side = (game_of // 2) % 2  # (the candidate's player index in each game: P1 in even pairs, P2 in odd)
        is_cand = player_of == cand_side
        h = {"c": torch.zeros(R, candidate.d, device=device), "o": torch.zeros(R, opponent.d, device=device)}
        done = torch.zeros(games, dtype=torch.bool, device=device)
        result = torch.zeros(games, device=device)  # the candidate's score
        gen = torch.Generator(device=device).manual_seed(seed)
        steps = 0
        cut_off_active = 0
        # (players that search: given the environment (to branch, between steps) and every row's observation each step)
        for p in (candidate, opponent):
            if hasattr(p, "attach"):
                p.attach(env, R, device)
        transfer_keys = tuple(obs.keys()) if need_events else ("valid", "forced", "first", "ids", "floats", "legal")
        while not bool(done.all()):
            o = {k: obs[k].to(device, non_blocking=(device.type == "cuda")) for k in transfer_keys}
            valid = o["valid"].bool() & ~done[game_of]
            forced = o["forced"].bool()
            first = o["first"].bool()
            prev_turn = obs["turn"].to(device, copy=True)
            for p in (candidate, opponent):
                if hasattr(p, "pre_step"):
                    p.pre_step(o, valid, amp)
            # (rows of games already counted keep playing a legal slot until the rest finish: their results are ignored)
            actions = o["legal"].argmax(-1).long()
            for key, player, mask in (("c", candidate, is_cand), ("o", opponent, ~is_cand)):
                rows = torch.nonzero(valid & mask).squeeze(-1)
                if rows.numel() == 0:
                    continue
                hp = torch.where(first[rows, None], torch.zeros_like(h[key][rows]), h[key][rows])
                logits, hn = player(o, rows, hp, amp)
                if getattr(player, "has_hist", False):
                    # Align hist_gru with CompleteGameBuffer/BPTT which only trains transitions on non-forced decisions
                    h[key][rows] = torch.where(forced[rows, None], hp, hn)
                else:
                    h[key][rows] = hn
                temp = getattr(player, "temperature", None)
                temp = temperature if temp is None else temp
                tk = getattr(player, "topk", None)
                tk = topk if tk is None else tk
                leg_r = o["legal"][rows] > 0
                logits_m = logits.float().masked_fill(~leg_r, float("-inf"))
                if temp <= 0:
                    a = logits_m.argmax(-1)
                else:
                    if tk > 0 and tk < logits_m.shape[-1]:
                        top_vals, top_idx = torch.topk(logits_m, k=tk, dim=-1)
                        logits_tk = torch.full_like(logits_m, float("-inf"))
                        logits_tk.scatter_(1, top_idx, top_vals)
                        logits_m = torch.where(leg_r, logits_tk, torch.full_like(logits_m, float("-inf")))
                    a = torch.multinomial(torch.softmax(logits_m / temp, -1), 1, generator=gen).squeeze(-1)
                actions[rows] = a
            obs = env.step(actions.to(torch.uint8).cpu())
            ended = obs["ended"].to(device).bool() & ~done
            if bool(ended.any()):
                out = obs["outcome"].to(device).float()  # (P1's side: 1, -1, 0)
                cut_off_active += int((ended & (out == 0) & (prev_turn >= max_turns)).sum().item())
                cand_out = torch.where(cand_side[::2] == 0, out, -out)  # (per game: is_cand's side of game g)
                result = torch.where(ended, (cand_out + 1) / 2, result)
                done |= ended
            steps += 1
        stats = env.stats()
    finally:
        env.close()
    pair = result.view(-1, 2).mean(-1).cpu()
    n = pair.numel()
    score = float(pair.mean())
    se = float(pair.std(unbiased=True) / math.sqrt(n)) if n > 1 else float("nan")
    r = result.cpu()
    return {"games": games, "score": score, "se": se, "wins": int((r == 1).sum()), "losses": int((r == 0).sum()),
            "ties": int((r == 0.5).sum()), "steps": steps, "seconds": round(time.time() - t0, 1), "cut_off": cut_off_active,
            "invalid_actions": int(stats["invalid_actions"]), "temperature": temperature}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", help="sp:PATH or pv:PATH, optionally @nomem,nolog,t=X")
    ap.add_argument("opponent", help="sp:PATH or pv:PATH, optionally @nomem,nolog,t=X")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=1.0, help="both players' (unless a player has its own t=X); 0: argmax")
    ap.add_argument("--topk", type=int, default=0, help="if >0 and temperature>0, sample from top-k legal actions only")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "duel" / "teamset"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=None)
    ap.add_argument("--shares", default=None, help="comma-separated team pool weights, e.g. 1,1,1")
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    c, o = make_player(args.candidate, device), make_player(args.opponent, device)
    teams = (args.teams_a, args.teams_b, args.teams_c) if args.teams_c else (args.teams_a, args.teams_b)
    shares = tuple(float(x) for x in args.shares.split(",")) if args.shares else None
    r = play(c, o, games=args.games, tables=args.tables, teams=teams, shares=shares, threads=args.threads, seed=args.seed,
             temperature=args.temperature, topk=args.topk, device=device, max_turns=args.max_turns)
    print(f"{args.candidate} vs {args.opponent}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} over {r['games']} games "
          f"({r['wins']}-{r['losses']}-{r['ties']}), {r['seconds']} s; cut off {r['cut_off']}, invalid actions {r['invalid_actions']}")


if __name__ == "__main__":
    main()

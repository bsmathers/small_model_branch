# Ataraxos-style Self-Play: Remaining Open Items (Post-`v12`)

> **Status:** This document originated as the `v1 → v2` roadmap (2026-11-25). Almost all original Sections 1–2 items (`--filter-quantile`, higher EMA, `T=0` argmax eval, past-snapshot league & evals, hidden-team `belin@3` belief head, `TD λ=0.6`, `--value-all`, `4096–6144` games/iter, `g_trunk` / calibration logging, and stateless `LoxiasModel` distillation) have since shipped across `v2–v12`. See [`DEVLOG.md`](DEVLOG.md) for the complete history.

Active successor backlogs:
- **Search:** [`REPORT_SEARCH.md`](REPORT_SEARCH.md) and workspace `SEARCH_VARIANTS_TODO.md`
- **Model Architecture & Inputs:** [`REPORT_MODEL_ARCHITECTURE.md`](REPORT_MODEL_ARCHITECTURE.md), [`REPORT_MODEL_INPUTS.md`](REPORT_MODEL_INPUTS.md), and workspace `MODEL_FEATURES_TODO.md`
- **Safe Human Exploitation:** [`REPORT_HUMAN_EXPLOITATION.md`](REPORT_HUMAN_EXPLOITATION.md)

## Remaining Unimplemented Items from the Original `v1` List

- [ ] **Automatic off-machine checkpoint backups** of `latest.pt` and `ema_*.pt` snapshots (e.g. to a Hugging Face repo or object store) so Vast.ai host terminations never lose runs.
- [ ] **External benchmark evals against `TaurosV0` / `Kakuna` / `MetapodV0` / `oak` / `Foul Play`** integrated directly into the automated eval harness (beyond `base`, `v1`, `v11`, `w10000`).
- [ ] **Production test-time search on `v12`** (`oak` Bayesian Joint ExMMD / RD over `belin@3`-sampled hidden worlds using `v12`'s `val_layer=4` leaves, `opp_pol_10`, and `joint_q [9×10]`).
- [ ] **Sparse post-facto search-label reverse-KL magnet** (1–3% high-leverage turns, never full search-played RL trajectories).

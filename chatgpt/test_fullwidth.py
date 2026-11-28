#!/usr/bin/env python3
"""Numerical tests, plus optional real-simulator/recurrent-training integration.

python chatgpt/test_fullwidth.py
python chatgpt/test_fullwidth.py --checkpoint /path/to/checkpoint.pt [pool overrides]
Integration runs on CPU and uses short capped games; it does not measure strength.
"""
import argparse
import copy
from dataclasses import replace
from pathlib import Path
import unittest

import torch

from common import checkpoint_args, path_options, validate_paths
from matrix_game import solve, best_response, assess_independent
from fullwidth_search import SearchConfig, FullWidthSearch, load_model, pool_matches, reverse_public_events, nonzero_seeds

OPTIONS = None


def game(M, p=None, q=None, **kw):
    M = torch.tensor(M, dtype=torch.float32)
    if M.ndim == 2:
        M = M[None, None]
    n, w, a, b = M.shape
    p = torch.full((n, a), 1/a) if p is None else torch.tensor(p, dtype=torch.float32).reshape(n, a)
    q = torch.full((n, w, b), 1/b) if q is None else torch.tensor(q, dtype=torch.float32).reshape(n, w, b)
    return solve(M, p, q, torch.ones_like(p, dtype=torch.bool), torch.ones_like(q, dtype=torch.bool), **kw)


class MatrixTests(unittest.TestCase):
    def test_loss_ignores_illegal_slots_under_common_logit_shift(self):
        from exit_train import terms
        legal = torch.tensor([[True, True, False]])
        prior = torch.tensor([[.5, .5, 0.]])
        target = torch.tensor([[.25, .75, 0.]])
        for direction in ("reverse", "forward"):
            results = []
            for shift in (0., -100000.):
                logits = (torch.tensor([[1., -1., 0.]])+shift).requires_grad_(True)
                policy, anchor, _ = terms(logits, torch.zeros(1, 3), legal, target, prior,
                                           torch.full((1, 3), 1/3), direction)
                loss = policy.sum()+anchor.sum()
                loss.backward()
                self.assertEqual(float(logits.grad[0, 2]), 0)
                results.append((loss.detach(), logits.grad))
            torch.testing.assert_close(results[0][0], results[1][0])
            torch.testing.assert_close(results[0][1], results[1][1])

    def test_full_width_seed_bits(self):
        s = nonzero_seeds((4096,), torch.Generator().manual_seed(234))
        self.assertTrue(bool((s != 0).all()))
        # Both high bits must vary: the earlier positive 62-bit draw omitted them.
        self.assertTrue(bool((s < 0).any()) and bool((s > 0).any()))
        self.assertTrue(bool(((s >> 62) & 1).any()))

    def test_noisy_softmax_bias_but_reverse_kl_expectimax_gradient_cancels(self):
        from exit_train import terms
        # Safe=0. Gamble: +1/3 with p=3/4, -1 with p=1/4. Both true means 0.
        M = torch.tensor([[[[0.], [1/3]]], [[[0.], [-1.]]]])
        p = torch.full((2, 2), .5)
        q = torch.ones(2, 1, 1)
        legal = torch.ones(2, 2, dtype=torch.bool)
        out = solve(M, p, q, legal, q.bool(), mode="expectimax", tau=.1)
        weights = torch.tensor([.75, .25])
        self.assertGreater(float((weights*out["policy"][:, 1]).sum()), .7)
        for direction in ("reverse", "forward"):
            theta = torch.zeros(2, requires_grad=True)
            loss, _, _ = terms(theta.expand(2, 2), torch.zeros(2, 3), legal, out["policy"], p,
                               torch.full((2, 3), 1/3), direction)
            (loss*weights).sum().backward()
            if direction == "reverse":
                self.assertLess(float(theta.grad.abs().max()), 2e-6)
            else:
                self.assertLess(float(theta.grad[1]), -.2)

    def test_nash_noise_bias_and_independent_q_correction(self):
        # True payoff is zero everywhere. Noisy risky row produces a pessimistic
        # same-sample opponent response and suppresses that action in BOTH samples.
        M = torch.tensor([[[[0., 0.], [.5, -.5]]], [[[0., 0.], [-.5, .5]]]])
        p, q = torch.full((2, 2), .5), torch.full((2, 1, 2), .5)
        out = solve(M, p, q, p.bool(), q.bool(), tau=.1, iterations=1024)
        self.assertTrue(bool((out["policy"][:, 1] < .45).all()))
        self.assertTrue(bool((out["q"][:, 1] < -.01).all()))
        # Exhaustively average both equally likely INDEPENDENT validation outcomes.
        samples = M[:, 0].unsqueeze(0).unsqueeze(0).expand(2, 1, 2, 2, 2)
        audited = assess_independent(samples, out["policy"], p, out["opponent"], q)
        torch.testing.assert_close(audited["q"], torch.zeros(2, 2))

    def test_paired_gain_se_keeps_common_noise_covariance(self):
        noise = torch.tensor([-1., 1., -.5, .5]).view(1, 1, 4, 1, 1)
        samples = noise.expand(1, 1, 4, 2, 1)
        result = assess_independent(samples, torch.tensor([[1., 0.]]), torch.tensor([[.5, .5]]),
                                    torch.ones(1, 1, 1), torch.ones(1, 1, 1))
        self.assertEqual(float(result["gain"]), 0)
        self.assertEqual(float(result["gain_se"]), 0)
        self.assertGreater(float(samples[:, :, :, 0].var()), 0)

    def test_crossfit_gradient_linear_in_q_and_stable_at_small_tau(self):
        from exit_train import terms
        prior = torch.tensor([[.3, .7]])
        samples = torch.tensor([[.2, -.6], [-.4, .8]])
        weights = torch.tensor([.4, .6])
        mean = (samples*weights[:, None]).sum(0, keepdim=True)
        def gradient(q, w):
            theta = prior.log().flatten().clone().requires_grad_(True)
            n = len(q)
            loss, _, _ = terms(theta.expand(n, 2), torch.zeros(n, 3), torch.ones(n, 2, dtype=torch.bool),
                               prior.expand(n, 2), prior.expand(n, 2), torch.full((n, 3), 1/3), "reverse",
                               cross_q=q, cross_prior=prior.expand(n, 2), tau=torch.full((n,), .001))
            (loss*w).sum().backward()
            return theta.grad
        torch.testing.assert_close(gradient(samples, weights), gradient(mean, torch.ones(1)), atol=3e-5, rtol=1e-6)

    def test_matching_pennies_rmplus(self):
        r = game([[1, -1], [-1, 1]], tau=0, solver="rmplus")
        torch.testing.assert_close(r["policy"], torch.tensor([[.5, .5]]))
        self.assertLess(float(r["gap"].max()), 1e-6)

    def test_dominance_rmplus(self):
        r = game([[1, .5], [-1, -1]], tau=0, solver="rmplus", iterations=2048)
        self.assertGreater(float(r["policy"][0, 0]), .999)
        self.assertLess(float(r["gap"].max()), 1e-4)

    def test_zero_game_preserves_priors(self):
        for solver in ("mirror", "rmplus"):
            r = game([[0, 0], [0, 0]], p=[.9, .1], q=[.2, .8], tau=.1, solver=solver)
            torch.testing.assert_close(r["policy"], torch.tensor([[.9, .1]]))
            torch.testing.assert_close(r["opponent"], torch.tensor([[[.2, .8]]]))

    def test_expectimax_closed_form(self):
        r = game([[1, -1], [0, 0]], p=[.2, .8], q=[.75, .25], tau=.3, mode="expectimax")
        expected = torch.softmax(torch.tensor([.2, .8]).log()+torch.tensor([.5, 0])/.3, 0)
        torch.testing.assert_close(r["policy"][0], expected)
        self.assertGreater(float(r["fixed_opponent_gain"]), 0)

    def test_regularized_saddle_best_responses(self):
        M = torch.tensor([[[[.8, -.6], [-.3, .7]]]])
        p, q = torch.tensor([[.8, .2]]), torch.tensor([[[.3, .7]]])
        r = game(M.tolist(), p.tolist(), q.tolist(), tau=.2, iterations=2048, tolerance=1e-6)
        ux = (M @ r["opponent"].unsqueeze(-1)).squeeze(-1).squeeze(1)
        uy = -(M.transpose(-1, -2) @ r["policy"][:, None, :, None]).squeeze(-1)
        bx, _ = best_response(ux, p, torch.ones_like(p, dtype=torch.bool), .2)
        by, _ = best_response(uy, q, torch.ones_like(q, dtype=torch.bool), .2)
        torch.testing.assert_close(r["policy"], bx, atol=2e-3, rtol=0)
        torch.testing.assert_close(r["opponent"], by, atol=2e-3, rtol=0)
        self.assertLess(float(r["gap"]), 2e-6)

    def test_rmplus_regularized_gap(self):
        r = game([[.8, -.6], [-.3, .7]], p=[.8, .2], q=[.3, .7], tau=.2,
                 solver="rmplus", iterations=4096)
        self.assertLess(float(r["gap"]), .01)

    def test_worlds_share_own_policy(self):
        # A clairvoyant policy would obtain 1; one shared policy can only obtain 0.
        r = game([[[[1], [-1]], [[-1], [1]]]], tau=.1)
        torch.testing.assert_close(r["policy"], torch.tensor([[.5, .5]]))
        self.assertAlmostEqual(float(r["value"]), 0)

    def test_world_local_column_permutation(self):
        M = torch.tensor([[[[.8, -.6], [-.3, .7]], [[.1, -.2], [.5, .3]]]])
        p, q = [[[.6, .4]]], [[[.2, .8], [.7, .3]]]
        r = game(M.tolist(), p, q, tau=.2)
        M[:, 1] = M[:, 1].flip(-1)
        q[0][1].reverse()
        s = game(M.tolist(), p, q, tau=.2)
        torch.testing.assert_close(r["policy"], s["policy"])

    def test_illegal_actions_never_gain_mass(self):
        M = torch.tensor([[[[0., 0, -100], [100, 100, 100]]]])
        r = solve(M, torch.ones(1, 2), torch.ones(1, 1, 3),
                  torch.tensor([[True, False]]), torch.tensor([[[True, True, False]]]))
        self.assertEqual(float(r["policy"][0, 1]), 0)
        self.assertEqual(float(r["opponent"][0, 0, 2]), 0)

    def test_pair_standard_error_pooling(self):
        vals = [torch.tensor([0., .5, 1., .5]), torch.tensor([1., 1.])]
        results = []
        for v in vals:
            results.append(dict(games=2*len(v), score=float(v.mean()), se=float(v.std()/len(v)**.5),
                                wins=0, losses=0, ties=0, seconds=0, invalid_actions=0, cut_off=0))
        pooled = pool_matches(results)
        all_v = torch.cat(vals)
        self.assertAlmostEqual(pooled["score"], float(all_v.mean()), places=6)
        self.assertAlmostEqual(pooled["se"], float(all_v.std()/len(all_v)**.5), places=6)

    def test_public_event_reversal_is_involution(self):
        events = torch.randint(0, 3, (2, 5, 12), dtype=torch.uint8)
        before = events.clone()
        torch.testing.assert_close(reverse_public_events(reverse_public_events(events)), events)
        torch.testing.assert_close(before, events)

    def test_terminal_value_perspective(self):
        # Engine outcomes always use P1's sign, independent of requested perspective.
        class TerminalEnv:
            def branch(self, *args, **kwargs):
                n = len(args[0])
                return dict(ids=torch.zeros(n, 1), floats=torch.zeros(n, 1), events=torch.zeros(n, 1, 12),
                            n_events=torch.zeros(n), legal=torch.zeros(n, 9), valid=torch.zeros(n),
                            ended=torch.ones(n), outcome=torch.tensor([1., 1., -1., -1.]))
        search = FullWidthSearch(torch.nn.Linear(1, 1))
        rows, zeros = torch.arange(4), torch.zeros(4, dtype=torch.long)
        value, valid = search._leaf(TerminalEnv(), rows, zeros, zeros, zeros+1, zeros+1, torch.zeros(4, 1), False)
        torch.testing.assert_close(value, torch.tensor([1., -1., -1., 1.]))
        opposite, _ = search._leaf(TerminalEnv(), rows, zeros, zeros, zeros+1, zeros+1, torch.zeros(4, 1), False, opposite=True)
        torch.testing.assert_close(opposite, -value)
        self.assertTrue(bool(valid.all()))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if OPTIONS is None or OPTIONS.checkpoint is None:
            raise unittest.SkipTest("Pass --checkpoint to test simulator and ExIt integration")
        cls.model, cls.ck = load_model(OPTIONS.checkpoint, "cpu")
        cls.recipe = checkpoint_args(cls.ck, {k: getattr(OPTIONS, k) for k in ("tables", "teams_a", "teams_b", "share_a")})
        validate_paths(cls.recipe)
        cls.recipe.max_turns = 12

    def environment(self):
        from pkrl import Env
        a = self.recipe
        env = Env(2, 2, 9123, a.tables, (a.teams_a, a.teams_b), share_a=a.share_a, max_turns=12)
        self.addCleanup(env.close)
        return env

    def test_long_log_evaluation_matches_training(self):
        from fullwidth_search import NetworkPlayer, FullWidthPlayer
        from exit_train import read_step
        env = self.environment()
        o = {k: v.clone() for k, v in env.reset().items()}
        rows = torch.nonzero(o["valid"]).flatten()
        # Force >16 events, where the old evaluation path and training differed.
        o["events"] = o["events"][:, :1].repeat(1, 32, 1)
        o["n_events"].fill_(20)
        o["forced"].fill_(1)  # Root inference only; no search needed for this check.
        h = torch.zeros(env.rows, self.model.cfg.d)
        with torch.no_grad():
            ix, expected, _, expected_h = read_step(self.model, o, h, False)
            logits, hn = NetworkPlayer(self.model)(o, rows, h[rows], False)
            teacher_logits, teacher_h = FullWidthPlayer(self.model, SearchConfig())(o, rows, h[rows], False)
        torch.testing.assert_close(rows, ix)
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(hn, expected_h[rows])
        torch.testing.assert_close(teacher_logits, expected)
        torch.testing.assert_close(teacher_h, hn)

    def test_full_width_dice_chunking_and_live_state(self):
        env, control = self.environment(), self.environment()
        o = {k: v.clone() for k, v in env.reset().items()}
        control.reset()
        rows = torch.nonzero(o["valid"]).flatten()[:1]
        with torch.no_grad():
            logits, _, h = self.model.step(o["ids"][rows], o["floats"][rows], o["events"][rows], o["n_events"][rows],
                                            o["legal"][rows], torch.zeros(len(rows), self.model.cfg.d))
        config = SearchConfig(worlds=2, chance_samples=2, validation_samples=3, branch_batch=127)
        seeds = []
        original = env.branch
        def spy(*args, **kwargs):
            if "observe" not in kwargs:
                seeds.extend(args[4].tolist())
                self.assertTrue(bool((args[4] != 0).all()))
                self.assertTrue(bool((kwargs["det_seeds"] != 0).all()))
            return original(*args, **kwargs)
        env.branch = spy
        a = FullWidthSearch(self.model, config, seed=432).search(env, o, rows, logits, h)
        b = FullWidthSearch(self.model, replace(config, branch_batch=64), seed=432).search(env, o, rows, logits, h)
        torch.testing.assert_close(a["payoff"], b["payoff"], atol=2e-6, rtol=0)
        self.assertTrue(bool((a["counts"][a["legal_cells"]] == 2).all()))
        self.assertLessEqual(len(set(seeds)), 10)  # Common dice per world/sample, across every pair.
        self.assertTrue(bool((a["validation_counts"][a["legal_cells"]] == 3).all()))
        torch.testing.assert_close(a["validation_q"], (a["validation_payoff"] @ a["opponent"].unsqueeze(-1)).squeeze(-1).mean(1))
        no_audit = FullWidthSearch(self.model, replace(config, validation_samples=0), seed=432).search(env, o, rows, logits, h)
        torch.testing.assert_close(a["policy"], no_audit["policy"])
        torch.testing.assert_close(a["valid_target"], no_audit["valid_target"])
        self.assertTrue(bool(a["valid_target"].all()))
        # Poison true opponent rows: searching one player's view must never read them.
        poisoned = {k: v.clone() for k, v in o.items()}
        poisoned["ids"][1] = 30000
        poisoned["events"][1] = 255
        c = FullWidthSearch(self.model, config, seed=432).search(env, poisoned, rows, logits, h)
        torch.testing.assert_close(a["payoff"], c["payoff"])
        actions = o["legal"].argmax(-1).to(torch.uint8)
        after, expected = env.step(actions), control.step(actions)
        for k in after:
            torch.testing.assert_close(after[k], expected[k])
        self.assertEqual(env.stats(), control.stats())

    def test_exit_replay_matches_collection_and_updates(self):
        from exit_train import collect, measure, fit, fingerprint
        a = argparse.Namespace(games=2, threads=2, collect_steps=4, search_fraction=1., max_labels_per_step=4,
                               student_rollouts=False, row_batch=2, chunk=2, epochs=1, lr=1e-6,  # (exit_train's default;
                               # 1e-5 and above overshoot on a corpus this small: the objective rises on its own data)
                               anchor_weight=.1, value_weight=.1, grad_clip=.5, kl_direction="reverse", policy_objective="crossfit")
        corpus = collect(self.model, self.recipe, a, SearchConfig(worlds=1, chance_samples=1, branch_batch=128), seed=99)
        data = corpus["tensors"]
        rows = torch.arange(4)
        before = measure(self.model, data, rows, a)
        self.assertLess(abs(before["anchor_kl"]), 1e-6)
        self.assertLess(abs(before["value_kl"]), 1e-6)
        self.assertGreater(before["labels"], 0)
        student = copy.deepcopy(self.model)
        trained = fit(student, data, rows, a, 100)
        self.assertGreater(trained["updates"], 0)
        self.assertNotEqual(fingerprint(student), fingerprint(self.model))
        after = measure(student, data, rows, a)
        self.assertLess(after["policy_loss"], before["policy_loss"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    path_options(parser)
    OPTIONS, unittest_args = parser.parse_known_args()
    torch.set_num_threads(2)
    unittest.main(argv=[__file__, *unittest_args])

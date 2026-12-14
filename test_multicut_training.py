"""Unit and integration tests for Section 3.1 Multicut Training (pgs 8-10, App. E/H)."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from edge_representation_gcn import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_IRIS_DEPTH,
    DEFAULT_RANDOM_DEPTH,
)
from multicut_ilp_solver import (
    annotate_npz_with_optimal_solutions,
    compute_multicut_objective,
    compute_optimal_objective_ratio,
    is_feasible_multicut,
    solve_multicut_ilp,
)
from multicut_losses import (
    AlphaSchedule,
    BinaryCrossEntropyMulticutLoss,
    CycleConsistencyLoss,
    MulticutLoss,
    batch_chordless_cycles,
    extract_chordless_cycles,
)
from multicut_training import (
    MulticutDataset,
    MulticutTrainer,
    TrainingConfig,
    collate_training_samples,
    make_irismp_training_config,
    make_randommp_training_config,
)


def _brute_force_multicut_optimum(
    num_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exhaustively enumerate all 2^|E| binary edge labelings to verify exact ILP."""

    num_edges = len(edges)
    best_cost = float("inf")
    best_y = np.zeros(num_edges, dtype=np.int8)
    for mask in range(1 << num_edges):
        y = np.asarray([(mask >> i) & 1 for i in range(num_edges)], dtype=np.int8)
        if not is_feasible_multicut(num_nodes, edges, y):
            continue
        cost = float(np.dot(weights, y))
        if cost < best_cost:
            best_cost = cost
            best_y = y
    return best_cost, best_y


def _naive_ccl_reference(
    probs: list[float],
    cycles_by_length: dict[int, list[list[int]]],
    alpha: float,
    *,
    only_cut_edges: bool,
    cut_threshold: float = 0.5,
) -> float:
    """Direct scalar Python translation of Formula (9) for testing."""

    total = 0.0
    for cycles in cycles_by_length.values():
        for cyc in cycles:
            for i, e in enumerate(cyc):
                p_e = probs[e]
                if only_cut_edges and p_e < cut_threshold:
                    continue
                prod = 1.0
                for j, e_other in enumerate(cyc):
                    if j != i:
                        prod *= 1.0 - probs[e_other]
                total += p_e * prod
    return alpha * total


class TestMulticutILPSolver(unittest.TestCase):
    """Verify exact cutting-plane ILP solver (Definition 1, Eq. 1-2)."""

    def test_matches_brute_force_on_fig2b_and_random_small_graphs(self) -> None:
        # 1. Figure 2(b) 4-node graph from page 6
        fig2_edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        fig2_weights = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)
        sol = solve_multicut_ilp(4, fig2_edges, fig2_weights)
        bf_cost, _ = _brute_force_multicut_optimum(4, fig2_edges, fig2_weights)
        self.assertTrue(is_feasible_multicut(4, fig2_edges, sol.edge_labels))
        self.assertAlmostEqual(sol.objective, bf_cost, places=10)
        self.assertEqual(sol.edge_labels.tolist(), [0, 0, 1, 0, 1])

        # 2. Complete graph K_5 with random signed weights (10 edges -> 1024 configs)
        rng = np.random.default_rng(123)
        k5_edges = np.asarray([(u, v) for u in range(5) for v in range(u + 1, 5)], dtype=np.int64)
        for _ in range(5):
            w = rng.normal(0.0, 2.0, size=len(k5_edges))
            sol = solve_multicut_ilp(5, k5_edges, w)
            bf_cost, _ = _brute_force_multicut_optimum(5, k5_edges, w)
            self.assertTrue(is_feasible_multicut(5, k5_edges, sol.edge_labels))
            self.assertAlmostEqual(sol.objective, bf_cost, places=9)

        # 3. Sparse 6-node graph with chordless 4-cycle and 5-cycle
        sparse_edges = np.asarray(
            [[0, 1], [1, 2], [2, 3], [3, 0], [3, 4], [4, 5], [5, 0], [1, 4]],
            dtype=np.int64,
        )
        for _ in range(5):
            w = rng.normal(0.0, 2.0, size=len(sparse_edges))
            sol = solve_multicut_ilp(6, sparse_edges, w)
            bf_cost, _ = _brute_force_multicut_optimum(6, sparse_edges, w)
            self.assertTrue(is_feasible_multicut(6, sparse_edges, sol.edge_labels))
            self.assertAlmostEqual(sol.objective, bf_cost, places=9)

    def test_edge_cases_all_positive_all_negative_and_disconnected(self) -> None:
        edges = np.asarray([[0, 1], [1, 2], [0, 2]], dtype=np.int64)

        sol_pos = solve_multicut_ilp(3, edges, np.asarray([1.0, 2.0, 3.0]))
        self.assertEqual(sol_pos.edge_labels.tolist(), [0, 0, 0])
        self.assertEqual(sol_pos.objective, 0.0)
        self.assertEqual(sol_pos.iterations, 1)

        sol_neg = solve_multicut_ilp(3, edges, np.asarray([-1.0, -2.0, -3.0]))
        self.assertEqual(sol_neg.edge_labels.tolist(), [1, 1, 1])
        self.assertAlmostEqual(sol_neg.objective, -6.0, places=10)
        self.assertEqual(sol_neg.iterations, 1)

        # Disconnected: triangle (0,1,2) + isolated edge (3,4)
        disc_edges = np.asarray([[0, 1], [1, 2], [0, 2], [3, 4]], dtype=np.int64)
        disc_w = np.asarray([2.0, 2.0, -1.0, -5.0])
        sol_disc = solve_multicut_ilp(5, disc_edges, disc_w)
        self.assertTrue(is_feasible_multicut(5, disc_edges, sol_disc.edge_labels))
        self.assertEqual(sol_disc.edge_labels.tolist(), [0, 0, 0, 1])
        self.assertAlmostEqual(sol_disc.objective, -5.0, places=10)

    def test_optimal_objective_ratio_metric(self) -> None:
        self.assertAlmostEqual(compute_optimal_objective_ratio(-10.0, -10.0), 1.0)
        self.assertAlmostEqual(compute_optimal_objective_ratio(-7.5, -10.0), 0.75)
        self.assertAlmostEqual(compute_optimal_objective_ratio(2.0, -10.0), 0.0)
        self.assertAlmostEqual(compute_optimal_objective_ratio(0.0, 0.0), 1.0)
        self.assertAlmostEqual(compute_optimal_objective_ratio(0.5, 0.0), 0.0)

    def test_annotate_npz_roundtrip(self) -> None:
        graphs = [
            {
                "nodes": np.zeros((4, 2), dtype=np.float64),
                "edges": np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64),
                "edge_weights": np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64),
            },
            {
                "nodes": np.zeros((3, 2), dtype=np.float64),
                "edges": np.asarray([[0, 1], [1, 2], [0, 2]], dtype=np.int64),
                "edge_weights": np.asarray([3.0, -2.0, -1.0], dtype=np.float64),
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "raw.npz"
            dst = Path(tmpdir) / "annotated.npz"
            np.savez_compressed(src, graphs=np.asarray(graphs, dtype=object))

            annotate_npz_with_optimal_solutions(src, dst, num_workers=1)
            with np.load(dst, allow_pickle=True) as archive:
                loaded = archive["graphs"]
                self.assertEqual(len(loaded), 2)
                self.assertEqual(loaded[0]["optimal_solution"].tolist(), [0, 0, 1, 0, 1])
                self.assertAlmostEqual(float(loaded[0]["optimal_cost"]), -3.0, places=10)
                self.assertEqual(loaded[1]["optimal_solution"].tolist(), [0, 1, 1])
                self.assertAlmostEqual(float(loaded[1]["optimal_cost"]), -3.0, places=10)


class TestChordlessCycles(unittest.TestCase):
    """Verify cc(G, l) enumeration and batch edge-index offsetting."""

    def test_complete_graph_k5_has_only_triangles(self) -> None:
        edges = np.asarray([(u, v) for u in range(5) for v in range(u + 1, 5)], dtype=np.int64)
        for max_l in (3, 8):
            cycles = extract_chordless_cycles(5, edges, max_length=max_l)
            self.assertEqual(list(cycles.keys()), [3])
            self.assertEqual(cycles[3].shape, (10, 3))

    def test_sparse_chordless_vs_chorded_cycles(self) -> None:
        # C4: 0-1-2-3-0 -> 1 chordless 4-cycle
        c4 = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64)
        self.assertEqual(extract_chordless_cycles(4, c4, max_length=3), {})
        cc4 = extract_chordless_cycles(4, c4, max_length=8)
        self.assertEqual(list(cc4.keys()), [4])
        self.assertEqual(cc4[4].shape, (1, 4))
        self.assertEqual(sorted(cc4[4][0].tolist()), [0, 1, 2, 3])

        # C4 + chord (0, 2): 2 triangles and NO 4-cycle
        c4_chord = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]], dtype=np.int64)
        cc_chord = extract_chordless_cycles(4, c4_chord, max_length=8)
        self.assertEqual(list(cc_chord.keys()), [3])
        self.assertEqual(cc_chord[3].shape, (2, 3))

        # Wheel W6 (hub 0 + 5-cycle 1-2-3-4-5-1): 5 triangles + 1 chordless 5-cycle
        w6 = np.asarray(
            [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 2], [2, 3], [3, 4], [4, 5], [1, 5]],
            dtype=np.int64,
        )
        cc_w6 = extract_chordless_cycles(6, w6, max_length=8)
        self.assertEqual(sorted(cc_w6.keys()), [3, 5])
        self.assertEqual(cc_w6[3].shape, (5, 3))
        self.assertEqual(cc_w6[5].shape, (1, 5))
        self.assertEqual(sorted(cc_w6[5][0].tolist()), [5, 6, 7, 8, 9])

        # Respect length bound l=4 on W6 -> only triangles, no 5-cycle
        cc_w6_l4 = extract_chordless_cycles(6, w6, max_length=4)
        self.assertEqual(list(cc_w6_l4.keys()), [3])

    def test_tree_has_no_cycles_and_batch_offsetting(self) -> None:
        tree = np.asarray([[0, 1], [1, 2], [1, 3]], dtype=np.int64)
        self.assertEqual(extract_chordless_cycles(4, tree, max_length=8), {})

        c3 = extract_chordless_cycles(
            3, np.asarray([[0, 1], [1, 2], [0, 2]], dtype=np.int64), max_length=8
        )
        c4 = extract_chordless_cycles(
            4, np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64), max_length=8
        )
        batched = batch_chordless_cycles([c3, {}, c4], [3, 3, 4])
        self.assertEqual(sorted(batched.keys()), [3, 4])
        self.assertEqual(sorted(batched[3][0].tolist()), [0, 1, 2])
        self.assertEqual(sorted(batched[4][0].tolist()), [6, 7, 8, 9])

    def test_irismp_precomputed_triangles_match_fast_extractor(self) -> None:
        iris_path = Path("dataset/irismp_test.npz")
        if not iris_path.exists():
            self.skipTest("dataset/irismp_test.npz not present")
        with np.load(iris_path, allow_pickle=True) as archive:
            g = archive["graphs"][0]
        num_nodes = len(g["nodes"])
        cc_pre = extract_chordless_cycles(
            num_nodes, g["edges"], max_length=3, precomputed_triangles=g["triangles"]
        )
        cc_auto = extract_chordless_cycles(num_nodes, g["edges"], max_length=3)
        set_pre = {tuple(sorted(row)) for row in cc_pre[3].tolist()}
        set_auto = {tuple(sorted(row)) for row in cc_auto[3].tolist()}
        self.assertEqual(set_pre, set_auto)


class TestLossesAndAlphaSchedule(unittest.TestCase):
    """Verify BCE, Formula (9) CCL, combined loss L = L_BCE + L_CCL, and AlphaSchedule."""

    def test_bce_matches_manual_and_boundary_is_finite(self) -> None:
        bce = BinaryCrossEntropyMulticutLoss(eps=1e-7)
        probs = torch.tensor([0.2, 0.8, 0.0, 1.0], dtype=torch.float64, requires_grad=True)
        targets = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
        loss = bce(probs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        assert probs.grad is not None
        self.assertTrue(torch.isfinite(probs.grad).all())

        # Exact manual check away from boundaries
        p2 = torch.tensor([0.25, 0.75], dtype=torch.float64)
        t2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
        expected = -0.5 * (np.log(0.75) + np.log(0.75))
        self.assertAlmostEqual(float(bce(p2, t2).item()), expected, places=12)

    def test_ccl_formula9_matches_reference_masked_and_unmasked(self) -> None:
        # Graph with 1 triangle (0,1,2) and 1 chordless 4-cycle (2,3,4,5)
        cycles = {
            3: torch.tensor([[0, 1, 2]], dtype=torch.long),
            4: torch.tensor([[2, 3, 4, 5]], dtype=torch.long),
        }
        cycles_py = {3: [[0, 1, 2]], 4: [[2, 3, 4, 5]]}
        probs_list = [0.85, 0.15, 0.30, 0.65, 0.20, 0.10]
        probs = torch.tensor(probs_list, dtype=torch.float64)

        for only_cut in (True, False):
            ccl = CycleConsistencyLoss(
                alpha=0.05, max_cycle_length=8, only_cut_edges=only_cut
            )
            res = ccl(probs, cycles, num_graphs=1)
            ref = _naive_ccl_reference(
                probs_list, cycles_py, alpha=0.05, only_cut_edges=only_cut
            )
            self.assertAlmostEqual(float(res.loss.item()), ref, places=12)
            self.assertAlmostEqual(res.raw_ccl, ref / 0.05, places=12)

    def test_ccl_exact_feasibility_penalties_and_boundary_gradients(self) -> None:
        cycles = {3: torch.tensor([[0, 1, 2]], dtype=torch.long)}
        alpha = 0.02
        ccl = CycleConsistencyLoss(alpha=alpha, max_cycle_length=3, only_cut_edges=True)

        # Single cut edge -> infeasible cycle -> penalty == alpha
        p_infeasible = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
        res_inf = ccl(p_infeasible, cycles)
        self.assertAlmostEqual(float(res_inf.loss.item()), alpha, places=12)
        res_inf.loss.backward()
        assert p_infeasible.grad is not None
        self.assertTrue(torch.isfinite(p_infeasible.grad).all())
        # Gradient pushes p[0] DOWN (+alpha) and p[1], p[2] UP (-alpha)
        self.assertTrue(
            torch.allclose(
                p_infeasible.grad,
                torch.tensor([alpha, -alpha, -alpha], dtype=torch.float64),
                atol=1e-12,
            )
        )

        # Two cut edges -> feasible -> penalty == 0, gradients finite (no 0/0 NaN!)
        p_two_cuts = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
        res_two = ccl(p_two_cuts, cycles)
        self.assertAlmostEqual(float(res_two.loss.item()), 0.0, places=12)
        res_two.loss.backward()
        assert p_two_cuts.grad is not None
        self.assertTrue(torch.isfinite(p_two_cuts.grad).all())

        # Zero cut edges (all < 0.5) -> penalty == 0 under only_cut_edges=True
        p_uncut = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64, requires_grad=True)
        res_uncut = ccl(p_uncut, cycles)
        self.assertEqual(float(res_uncut.loss.item()), 0.0)
        res_uncut.loss.backward()
        assert p_uncut.grad is not None
        self.assertTrue(torch.allclose(p_uncut.grad, torch.zeros_like(p_uncut)))

    def test_ccl_autograd_gradcheck(self) -> None:
        cycles = {
            3: torch.tensor([[0, 1, 2]], dtype=torch.long),
            4: torch.tensor([[1, 3, 4, 5]], dtype=torch.long),
        }
        # Stay away from the 0.5 threshold kink for smooth finite-difference gradcheck.
        probs = torch.tensor(
            [0.82, 0.18, 0.25, 0.77, 0.12, 0.31], dtype=torch.float64, requires_grad=True
        )
        for only_cut in (False, True):
            ccl = CycleConsistencyLoss(
                alpha=0.1, max_cycle_length=4, only_cut_edges=only_cut
            )
            passed = torch.autograd.gradcheck(
                lambda x: ccl(x, cycles).loss,
                (probs,),
                eps=1e-6,
                atol=1e-5,
            )
            self.assertTrue(passed)

    def test_ccl_batch_mean_graph_invariance(self) -> None:
        c1 = {3: torch.tensor([[0, 1, 2]], dtype=torch.long)}
        c2 = {4: torch.tensor([[0, 1, 2, 3]], dtype=torch.long)}
        p1 = torch.tensor([0.9, 0.1, 0.2], dtype=torch.float64)
        p2 = torch.tensor([0.8, 0.1, 0.1, 0.2], dtype=torch.float64)

        ccl = CycleConsistencyLoss(alpha=0.01, max_cycle_length=8, reduction="mean_graph")
        l1 = float(ccl(p1, c1, num_graphs=1).loss.item())
        l2 = float(ccl(p2, c2, num_graphs=1).loss.item())

        batched_c = batch_chordless_cycles([c1, c2], [3, 4])
        batched_p = torch.cat([p1, p2], dim=0)
        lb = float(ccl(batched_p, batched_c, num_graphs=2).loss.item())
        self.assertAlmostEqual(lb, 0.5 * (l1 + l2), places=12)

    def test_ccl_optimization_repairs_infeasible_triangle(self) -> None:
        cycles = {3: torch.tensor([[0, 1, 2]], dtype=torch.long)}
        # Start with infeasible prediction: edge 0 cut (sigmoid(2)=0.88), edges 1,2 uncut
        logits = torch.tensor([2.0, -2.0, -2.0], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.2)
        ccl = CycleConsistencyLoss(alpha=1.0, max_cycle_length=3, only_cut_edges=True)

        initial_loss = float(ccl(torch.sigmoid(logits), cycles).loss.item())
        for _ in range(50):
            opt.zero_grad()
            loss = ccl(torch.sigmoid(logits), cycles).loss
            loss.backward()
            opt.step()
        final_loss = float(ccl(torch.sigmoid(logits), cycles).loss.item())
        self.assertLess(final_loss, 0.05 * initial_loss)

    def test_alpha_schedule_appendix_h(self) -> None:
        sched = AlphaSchedule(
            target_alpha=0.01,
            start_instances=3_000_000,
            ramp_instances=100_000,
        )
        self.assertEqual(sched.value_at(0), 0.0)
        self.assertEqual(sched.value_at(3_000_000), 0.0)
        self.assertAlmostEqual(sched.value_at(3_050_000), 0.005, places=12)
        self.assertAlmostEqual(sched.value_at(3_100_000), 0.01, places=12)
        self.assertAlmostEqual(sched.value_at(3_150_000), 0.01, places=12)

        const_sched = AlphaSchedule(target_alpha=0.001, start_instances=0, ramp_instances=0)
        self.assertEqual(const_sched.value_at(0), 0.001)
        self.assertEqual(const_sched.value_at(500), 0.001)


class TestTrainingPipelineEndToEnd(unittest.TestCase):
    """Verify full supervised training loop, alpha ramp, metrics, checkpoints, and datasets."""

    @staticmethod
    def _make_synthetic_graph_dicts(count: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        dicts: list[dict[str, np.ndarray]] = []
        for _ in range(count):
            # 6-node complete graphs with two distinct asymmetric clusters (2 vs 4)
            n = 6
            edges = np.asarray(
                [(u, v) for u in range(n) for v in range(u + 1, n)], dtype=np.int64
            )
            cluster = np.asarray([0, 0, 1, 1, 1, 1], dtype=np.int64)
            rng.shuffle(cluster)
            same = cluster[edges[:, 0]] == cluster[edges[:, 1]]
            weights = np.where(
                same,
                rng.uniform(1.5, 3.0, size=len(edges)),
                rng.uniform(-3.0, -1.5, size=len(edges)),
            )
            dicts.append(
                {
                    "nodes": np.zeros((n, 2), dtype=np.float64),
                    "edges": edges,
                    "edge_weights": weights,
                }
            )
        return dicts

    def test_paper_presets_match_table1_and_appendix_eh(self) -> None:
        iris_cfg = make_irismp_training_config()
        self.assertEqual(iris_cfg.hidden_dim, DEFAULT_HIDDEN_DIM)
        self.assertEqual(iris_cfg.num_layers, DEFAULT_IRIS_DEPTH)
        self.assertEqual(iris_cfg.mlp_hidden_dims, (256, 256))
        self.assertTrue(iris_cfg.use_batch_norm)
        self.assertEqual(iris_cfg.batch_size, 200)
        self.assertEqual(iris_cfg.learning_rate, 1e-3)
        self.assertEqual(iris_cfg.weight_decay, 5e-4)
        self.assertEqual(iris_cfg.adam_betas, (0.9, 0.999))
        self.assertEqual(iris_cfg.alpha, 0.001)
        self.assertEqual(iris_cfg.max_cycle_length, 3)

        rand_cfg = make_randommp_training_config()
        self.assertEqual(rand_cfg.hidden_dim, DEFAULT_HIDDEN_DIM)
        self.assertEqual(rand_cfg.num_layers, DEFAULT_RANDOM_DEPTH)
        self.assertTrue(rand_cfg.use_batch_norm)
        self.assertEqual(rand_cfg.alpha, 0.01)
        self.assertEqual(rand_cfg.max_cycle_length, 8)
        self.assertEqual(rand_cfg.total_instances, 3_150_000)
        self.assertEqual(rand_cfg.ccl_start_instances, 3_000_000)
        self.assertEqual(rand_cfg.ccl_ramp_instances, 100_000)

    def test_end_to_end_training_with_alpha_schedule_and_checkpointing(self) -> None:
        train_dicts = self._make_synthetic_graph_dicts(16, seed=1)
        val_dicts = self._make_synthetic_graph_dicts(8, seed=2)

        train_ds = MulticutDataset.from_graph_dicts(
            train_dicts, max_cycle_length=3, precompute_cycles=False, ilp_workers=1
        )
        val_ds = MulticutDataset.from_graph_dicts(
            val_dicts, max_cycle_length=3, precompute_cycles=True, ilp_workers=1
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "ckpts"
            cfg = TrainingConfig(
                hidden_dim=16,
                num_layers=3,
                mlp_hidden_dims=(32, 32),
                use_batch_norm=True,
                alpha=0.05,
                max_cycle_length=3,
                only_cut_edges=True,
                ccl_start_instances=32,   # first 32 graphs: alpha == 0 (BCE only)
                ccl_ramp_instances=32,    # next 32 graphs: linear ramp 0 -> 0.05
                total_instances=96,       # final 32 graphs: constant alpha == 0.05
                eval_every_instances=32,
                batch_size=8,
                learning_rate=5e-3,
                weight_decay=5e-4,
                seed=42,
                device="cpu",
                checkpoint_dir=ckpt_dir,
                log_every_steps=100,
            )

            trainer = MulticutTrainer(cfg)
            init_val = trainer.evaluate(val_ds)
            history = trainer.fit(train_ds, val_ds)

            self.assertEqual(trainer.instances_seen, 96)
            self.assertEqual(len(history.train_steps), 12)  # 96 / 8 = 12 steps
            self.assertGreaterEqual(len(history.validations), 3)

            # Verify alpha schedule phases across steps
            alphas = [s.alpha for s in history.train_steps]
            self.assertEqual(alphas[:4], [0.0, 0.0, 0.0, 0.0])  # instances 8,16,24,32
            self.assertGreater(alphas[4], 0.0)
            self.assertLess(alphas[4], 0.05)
            self.assertAlmostEqual(alphas[-1], 0.05, places=12)

            # Verify learning occurred: loss dropped & validation quality improved
            self.assertLess(history.train_steps[-1].bce_loss, history.train_steps[0].bce_loss)
            final_val = history.validations[-1]
            self.assertGreaterEqual(final_val.optimal_objective_ratio, init_val.optimal_objective_ratio)
            self.assertGreater(final_val.optimal_objective_ratio, 0.85)
            self.assertGreaterEqual(final_val.raw_feasibility_ratio, 0.0)
            self.assertLessEqual(final_val.raw_feasibility_ratio, 1.0)

            # Verify checkpoint save & reload reproduces exact evaluation metrics
            best_ckpt = ckpt_dir / "best_model.pt"
            last_ckpt = ckpt_dir / "last_checkpoint.pt"
            self.assertTrue(best_ckpt.exists())
            self.assertTrue(last_ckpt.exists())

            reloaded = MulticutTrainer(cfg)
            reloaded.load_checkpoint(last_ckpt)
            self.assertEqual(reloaded.instances_seen, trainer.instances_seen)
            reloaded_val = reloaded.evaluate(val_ds)
            self.assertAlmostEqual(reloaded_val.bce_loss, final_val.bce_loss, places=6)
            self.assertAlmostEqual(
                reloaded_val.optimal_objective_ratio,
                final_val.optimal_objective_ratio,
                places=6,
            )

    def test_debug_logging_emits_training_loss_diagnostics(self) -> None:
        dicts = self._make_synthetic_graph_dicts(2, seed=9)
        ds = MulticutDataset.from_graph_dicts(
            dicts, max_cycle_length=3, precompute_cycles=True, ilp_workers=1
        )
        batch = collate_training_samples(
            [ds[0], ds[1]], include_cycles=True, max_cycle_length=3
        )
        cfg = TrainingConfig(
            hidden_dim=8,
            num_layers=2,
            mlp_hidden_dims=(16, 16),
            alpha=0.01,
            max_cycle_length=3,
            batch_size=2,
            num_epochs=1,
            device="cpu",
        )
        trainer = MulticutTrainer(cfg)
        with self.assertLogs(level=logging.DEBUG) as cm:
            _ = trainer.train_step(batch)
        joined = "\n".join(cm.output)
        self.assertIn("[BCE Loss]", joined)
        self.assertIn("[Formula 9 | CCL]", joined)
        self.assertIn("[Multicut Loss]", joined)

    def test_real_dataset_training_steps_if_present(self) -> None:
        iris_path = Path("dataset/irismp_test.npz")
        if iris_path.exists():
            ds_iris = MulticutDataset.from_npz(
                iris_path,
                limit=4,
                max_cycle_length=3,
                precompute_cycles=True,
                solve_missing_ilp=True,
                ilp_workers=1,
            )
            cfg_iris = make_irismp_training_config(
                hidden_dim=32,
                num_layers=4,
                mlp_hidden_dims=(32, 32),
                batch_size=2,
                num_epochs=1,
                device="cpu",
                log_every_steps=100,
            )
            trainer_iris = MulticutTrainer(cfg_iris)
            hist_iris = trainer_iris.fit(ds_iris, ds_iris)
            self.assertEqual(len(hist_iris.train_steps), 2)
            self.assertTrue(np.isfinite(hist_iris.train_steps[-1].loss))
            self.assertGreaterEqual(hist_iris.validations[-1].optimal_objective_ratio, 0.0)

        random_path = Path("dataset/randommp_test.npz")
        if random_path.exists():
            ds_rand = MulticutDataset.from_npz(
                random_path,
                limit=2,
                max_cycle_length=8,
                precompute_cycles=True,
                solve_missing_ilp=True,
                ilp_workers=1,
            )
            cfg_rand = make_randommp_training_config(
                hidden_dim=32,
                num_layers=4,
                mlp_hidden_dims=(32, 32),
                batch_size=2,
                total_instances=2,
                ccl_start_instances=0,
                ccl_ramp_instances=0,
                eval_every_instances=None,
                device="cpu",
                log_every_steps=100,
            )
            trainer_rand = MulticutTrainer(cfg_rand)
            hist_rand = trainer_rand.fit(ds_rand, ds_rand)
            self.assertEqual(len(hist_rand.train_steps), 1)
            self.assertTrue(np.isfinite(hist_rand.train_steps[-1].loss))
            self.assertGreater(hist_rand.train_steps[-1].alpha, 0.0)
            self.assertGreaterEqual(hist_rand.validations[-1].optimal_objective_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()

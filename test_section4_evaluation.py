"""Unit and integration tests for Section 4.1 & 4.2 evaluation, baselines, and ablations."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from edge_representation_gcn import build_multicut_graph
from multicut_ablations import (
    CCLAblationTrajectory,
    DepthSweepResult,
    Table3VariantResult,
    _compute_pca_2d,
    _ordered_cosine_similarity,
    plot_fig5,
    plot_fig6,
)
from multicut_baselines import (
    EdgeLogisticRegression,
    EdgeMLPBaseline,
    build_direct_edge_features,
    solve_multicut_gaec,
    solve_multicut_lp,
    train_direct_edge_baseline,
)
from multicut_benchmarks import (
    PAPER_TABLE1_RESULTS,
    harmonic_mean,
    load_multicut_txt_lines,
    load_opengm_h5_graph,
    solve_multicut_ilp_fast,
)
from multicut_evaluation import (
    evaluate_gnn_on_dataset,
    format_table1_log,
    format_table2_log,
    load_trained_multicut_model,
)
from multicut_ilp_solver import (
    compute_multicut_objective,
    is_feasible_multicut,
    solve_multicut_ilp,
)


class TestBenchmarksAndPaperHelpers(unittest.TestCase):
    """Verify benchmark loaders, harmonic mean, and fast cutting-plane ILP."""

    def test_harmonic_mean_matches_paper_table1(self) -> None:
        # Paper Table 1 RandomMP/GCN_W_BN: [0.9762, 0.9041, 0.9204, 0.8440, 0.7870] -> 0.8815
        hm = harmonic_mean([0.9762, 0.9041, 0.9204, 0.8440, 0.7870])
        self.assertIsNotNone(hm)
        assert hm is not None
        self.assertAlmostEqual(hm, PAPER_TABLE1_RESULTS["RandomMP/GCN_W_BN"]["h.mean"], places=3)

        # Single zero yields 0.0 (GIN0_W_BN Knott = 0.0000 -> h.mean = 0.0000)
        self.assertEqual(harmonic_mean([0.99, 0.74, 0.85, 0.55, 0.0]), 0.0)

        # OOM / OOT yields None
        self.assertIsNone(harmonic_mean([0.97, 0.88, 0.84, 0.56, "OOM"]))
        self.assertIsNone(harmonic_mean([0.99, 0.95, 0.99, 0.99, "OOT"]))

    def test_load_multicut_txt_lines(self) -> None:
        lines = [
            "MULTICUT",
            "0 1 -2.5",
            "2 1 3.0",
            "0 2 1.25",
            "1 0 -0.5",  # parallel edge -> summed to -3.0
            "2 2 9.0",   # self-loop -> ignored
        ]
        g = load_multicut_txt_lines(lines, name="toy.txt")
        self.assertEqual(g["num_nodes"], 3)
        self.assertEqual(g["edges"].tolist(), [[0, 1], [0, 2], [1, 2]])
        np.testing.assert_allclose(g["edge_weights"], [-3.0, 1.25, 3.0], atol=1e-12)

    def test_load_opengm_h5_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = Path(tmpdir) / "toy_opengm.h5"
            with h5py.File(h5_path, "w") as f:
                gm = f.create_group("gm")
                gm.create_dataset("numbers-of-states", data=np.array([3, 3, 3], dtype=np.uint64))
                # 3 pairwise factors: (0,1), (1,2), (0,2)
                factors = np.array(
                    [0, 16006, 2, 0, 1, 1, 16006, 2, 1, 2, 2, 16006, 2, 0, 2],
                    dtype=np.uint64,
                )
                gm.create_dataset("factors", data=factors)
                fg = gm.create_group("function-id-16006")
                # Pairs (equal, diff) -> weights = diff - equal: +2.0, -3.5, +1.0
                fg.create_dataset("values", data=np.array([0.0, 2.0, 3.5, 0.0, 1.0, 2.0], dtype=np.float64))

            g = load_opengm_h5_graph(h5_path)
            self.assertEqual(g["num_nodes"], 3)
            self.assertEqual(g["edges"].tolist(), [[0, 1], [0, 2], [1, 2]])
            np.testing.assert_allclose(g["edge_weights"], [2.0, 1.0, -3.5], atol=1e-12)

    def test_fast_ilp_matches_exact_ilp(self) -> None:
        rng = np.random.default_rng(7)
        edges = np.asarray([(u, v) for u in range(7) for v in range(u + 1, 7)], dtype=np.int64)
        for _ in range(5):
            w = rng.normal(0.0, 2.5, size=len(edges))
            sol_ref = solve_multicut_ilp(7, edges, w)
            sol_fast = solve_multicut_ilp_fast(7, edges, w)
            self.assertTrue(is_feasible_multicut(7, edges, sol_fast.edge_labels))
            self.assertAlmostEqual(sol_fast.objective, sol_ref.objective, places=8)


class TestClassicalAndDirectBaselines(unittest.TestCase):
    """Verify GAEC, Time-bounded GAEC, LP solver, LR, and MLP baselines."""

    def test_gaec_and_lp_exact_on_fig2b(self) -> None:
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        w = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)

        sol_gaec = solve_multicut_gaec(4, edges, w)
        self.assertTrue(is_feasible_multicut(4, edges, sol_gaec.edge_labels))
        self.assertAlmostEqual(sol_gaec.objective, -3.0, places=10)
        self.assertEqual(sol_gaec.edge_labels.tolist(), [0, 0, 1, 0, 1])

        sol_lp = solve_multicut_lp(4, edges, w)
        self.assertTrue(is_feasible_multicut(4, edges, sol_lp.edge_labels))
        self.assertAlmostEqual(sol_lp.objective, -3.0, places=10)

    def test_gaec_time_bounded_is_always_feasible(self) -> None:
        rng = np.random.default_rng(11)
        n = 30
        edges = np.asarray([(u, v) for u in range(n) for v in range(u + 1, n)], dtype=np.int64)
        w = rng.normal(0.0, 2.0, size=len(edges))
        sol_tb = solve_multicut_gaec(n, edges, w, time_limit=0.0)
        self.assertTrue(is_feasible_multicut(n, edges, sol_tb.edge_labels))
        self.assertTrue(sol_tb.extra["timed_out"])

    def test_lp_lower_bound_and_feasibility_on_random_graphs(self) -> None:
        rng = np.random.default_rng(19)
        edges = np.asarray([(u, v) for u in range(6) for v in range(u + 1, 6)], dtype=np.int64)
        for _ in range(5):
            w = rng.normal(0.0, 2.0, size=len(edges))
            ilp = solve_multicut_ilp(6, edges, w)
            lp = solve_multicut_lp(6, edges, w)
            self.assertTrue(is_feasible_multicut(6, edges, lp.edge_labels))
            # LP relaxation lower bound <= ILP optimum <= rounded feasible LP objective
            self.assertLessEqual(lp.extra["lp_bound"], ilp.objective + 1e-6)
            self.assertGreaterEqual(lp.objective, ilp.objective - 1e-6)

    def test_lr_and_mlp_directional_symmetry_and_training(self) -> None:
        torch.manual_seed(0)
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        edges_rev = edges[:, [1, 0]]
        w = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32)

        g1 = build_multicut_graph(4, edges, w)
        g2 = build_multicut_graph(4, edges_rev, w)

        for cls in (EdgeLogisticRegression, EdgeMLPBaseline):
            model = cls()
            model.eval()
            with torch.no_grad():
                p1, r1 = model.forward_graph(g1, round_solution=True)
                p2, r2 = model.forward_graph(g2, round_solution=True)
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6))
            self.assertTrue(torch.equal(r1.feasible_labels, r2.feasible_labels))

        # Smoke-test training on tiny annotated dicts
        sol = solve_multicut_ilp(4, edges, w.astype(np.float64))
        sample_dicts = [
            {
                "num_nodes": 4,
                "edges": edges,
                "edge_weights": w.astype(np.float64),
                "optimal_solution": sol.edge_labels,
                "optimal_cost": sol.objective,
            }
            for _ in range(10)
        ]
        lr_model = EdgeLogisticRegression()
        stats = train_direct_edge_baseline(lr_model, sample_dicts, epochs=5, batch_edges=32)
        self.assertLess(stats["final_bce"], 1.0)
        self.assertEqual(build_direct_edge_features(g1).shape, (10, 5))


class TestAblationAndPlottingHelpers(unittest.TestCase):
    """Verify PCA, cosine similarity ordering, checkpoint evaluation, and plot generation."""

    def test_pca_and_ordered_cosine_similarity(self) -> None:
        rng = np.random.default_rng(0)
        # 2 clear clusters in 16-D space
        c0 = rng.normal(loc=2.0, scale=0.1, size=(6, 16))
        c1 = rng.normal(loc=-2.0, scale=0.1, size=(6, 16))
        emb = np.vstack([c0, c1])
        pca = _compute_pca_2d(emb)
        self.assertEqual(pca.shape, (12, 2))
        sim, order = _ordered_cosine_similarity(emb)
        self.assertEqual(sim.shape, (12, 12))
        self.assertEqual(sorted(order.tolist()), list(range(12)))
        np.testing.assert_allclose(np.diag(sim), np.ones(12), atol=1e-6)
        self.assertTrue(np.all(sim >= -1.0 - 1e-6) and np.all(sim <= 1.0 + 1e-6))

    def test_plot_fig5_and_fig6_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            t3 = [
                Table3VariantResult(
                    name="- Laplacian",
                    use_edge_weights=False,
                    use_signed_norm=False,
                    use_batch_norm=False,
                    train_instances=[200, 400, 600],
                    train_bce=[0.69, 0.65, 0.64],
                    val_instances=[0, 600],
                    val_bce=[0.70, 0.65],
                    test_ratios={"IrisMP": 0.41},
                    train_time_s=1.0,
                ),
                Table3VariantResult(
                    name="+ signed norm. (= GCN_W)",
                    use_edge_weights=True,
                    use_signed_norm=True,
                    use_batch_norm=False,
                    train_instances=[200, 400, 600],
                    train_bce=[0.50, 0.25, 0.15],
                    val_instances=[0, 600],
                    val_bce=[0.68, 0.16],
                    test_ratios={"IrisMP": 0.96},
                    train_time_s=1.0,
                ),
                Table3VariantResult(
                    name="GCN_W_BN",
                    use_edge_weights=True,
                    use_signed_norm=True,
                    use_batch_norm=True,
                    train_instances=[200, 400, 600],
                    train_bce=[0.40, 0.15, 0.08],
                    val_instances=[0, 600],
                    val_bce=[0.68, 0.09],
                    test_ratios={"IrisMP": 0.98},
                    train_time_s=1.0,
                ),
            ]
            depth_res = DepthSweepResult(
                depths=[1, 4, 8, 12],
                iris_ratios=[0.85, 0.95, 0.98, 0.99],
                random_ratios=[0.40, 0.65, 0.72, 0.74],
                bsds_ratios=[0.60, 0.80, 0.86, 0.89],
                total_time_s=2.0,
            )
            p5 = plot_fig5(t3, depth_res, tmp / "fig5.png")
            self.assertTrue(p5.exists() and p5.stat().st_size > 1000)

            traj = CCLAblationTrajectory(
                dataset_name="RandomMP",
                branch_instances=3_000_000,
                no_ccl_instances=[3_000_000, 3_002_000, 3_004_000],
                no_ccl_feasibility=[0.64, 0.65, 0.65],
                no_ccl_opt_solutions=[0.56, 0.57, 0.57],
                no_ccl_opt_obj_ratio=[0.97, 0.97, 0.97],
                ccl_instances=[3_000_000, 3_002_000, 3_004_000],
                ccl_feasibility=[0.64, 0.69, 0.73],
                ccl_opt_solutions=[0.56, 0.55, 0.54],
                ccl_opt_obj_ratio=[0.97, 0.98, 0.99],
                alpha_target=0.01,
                max_cycle_length=6,
            )
            p6 = plot_fig6(traj, tmp / "fig6.png")
            self.assertTrue(p6.exists() and p6.stat().st_size > 1000)

    def test_trained_checkpoints_evaluate_cleanly_if_present(self) -> None:
        ckpt = Path("checkpoints/irismp/best_model.pt")
        data = Path("dataset/irismp_test_opt.npz")
        if ckpt.exists() and data.exists():
            model, _ = load_trained_multicut_model(ckpt, device="cpu")
            with np.load(data, allow_pickle=True) as arch:
                graphs = [dict(g) for g in arch["graphs"][:5]]
            res = evaluate_gnn_on_dataset(model, "IrisMP", graphs, device=torch.device("cpu"))
            self.assertIsInstance(res.opt_obj_ratio, float)
            self.assertGreater(float(res.opt_obj_ratio), 0.85)
            self.assertLessEqual(float(res.opt_obj_ratio), 1.0)

        # Ensure formatting helpers work cleanly on empty sequences
        self.assertIn("TABLE 1 COMPARISON", format_table1_log([]))
        self.assertIn("TABLE 2 (PAPER REFERENCE", format_table2_log([]))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Section 3.1 Signed Edge-Weighted GCN (Formulas 5-8)."""

from __future__ import annotations

import logging
from pathlib import Path
import unittest

import numpy as np
import torch

from edge_representation_gcn import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_IRIS_DEPTH,
    DEFAULT_RANDOM_DEPTH,
    EdgeRepresentationGCN,
    SignedGCNLayer,
    batch_multicut_graphs,
    build_multicut_graph,
    compute_signed_normalized_laplacian,
    initialize_node_features,
    load_multicut_graphs_from_npz,
    to_directed_edges,
)


class TestFormula8NodeInitialization(unittest.TestCase):
    """Verify Formula (8): x_u = (sum_{v in N+(u)} w_{u,v}, sum_{v in N-(u)} w_{u,v})."""

    def test_fig2b_graph_exact_values(self) -> None:
        # Fig 2(b), pg 6:
        # Nodes: 0=A, 1=B, 2=C, 3=D
        # Edges: (A,B)=+1, (A,C)=+1, (A,D)=-1, (B,C)=+2, (C,D)=-2
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        weights = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)
        graph = build_multicut_graph(4, edges, weights, dtype=torch.float64)

        x = initialize_node_features(graph.num_nodes, graph.edge_index, graph.edge_weights)
        expected = torch.tensor(
            [
                [2.0, -1.0],  # A: +1 + +1 = 2, -1 = -1
                [3.0, 0.0],   # B: +1 + +2 = 3, none = 0
                [3.0, -2.0],  # C: +1 + +2 = 3, -2 = -2
                [0.0, -3.0],  # D: none = 0, -1 + -2 = -3
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.allclose(x, expected, atol=1e-12))

    def test_zero_weight_and_isolated_node(self) -> None:
        # Node 2 has a zero-weight edge to node 0; node 3 is completely isolated.
        edges = np.asarray([[0, 1], [0, 2]], dtype=np.int64)
        weights = np.asarray([-2.5, 0.0], dtype=np.float64)
        graph = build_multicut_graph(4, edges, weights, dtype=torch.float64)

        x = initialize_node_features(graph.num_nodes, graph.edge_index, graph.edge_weights)
        expected = torch.tensor(
            [
                [0.0, -2.5],
                [0.0, -2.5],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.allclose(x, expected, atol=1e-12))


class TestFormula6SignedNormalizedLaplacian(unittest.TestCase):
    """Verify Formula (6): L_bar[v, u] = w_{v,u} / sqrt(deg_bar(u) * deg_bar(v))."""

    def test_matches_dense_matrix_formula(self) -> None:
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        weights = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)
        graph = build_multicut_graph(4, edges, weights, dtype=torch.float64)

        lap_weights, signed_deg = compute_signed_normalized_laplacian(
            graph.num_nodes, graph.edge_index, graph.edge_weights
        )

        # Dense reference: W_tilde and D_bar^(-1/2) W_tilde D_bar^(-1/2)
        w_mat = torch.zeros((4, 4), dtype=torch.float64)
        for (u, v), w in zip(edges.tolist(), weights.tolist()):
            w_mat[u, v] = w
            w_mat[v, u] = w
        deg_ref = w_mat.abs().sum(dim=1)
        d_inv_sqrt = torch.diag(deg_ref.pow(-0.5))
        l_bar_dense = d_inv_sqrt @ w_mat @ d_inv_sqrt

        self.assertTrue(torch.allclose(signed_deg, deg_ref, atol=1e-12))
        for idx in range(graph.edge_index.shape[1]):
            src = int(graph.edge_index[0, idx].item())
            dst = int(graph.edge_index[1, idx].item())
            self.assertAlmostEqual(
                float(lap_weights[idx].item()),
                float(l_bar_dense[src, dst].item()),
                places=12,
            )

    def test_zero_degree_is_finite_in_forward_and_backward(self) -> None:
        edges = np.asarray([[0, 1], [2, 3]], dtype=np.int64)
        weights = torch.tensor([1.5, 0.0], dtype=torch.float64, requires_grad=True)
        edge_index, dir_weights = to_directed_edges(
            edges, weights, num_nodes=5, dtype=torch.float64
        )
        lap_weights, signed_deg = compute_signed_normalized_laplacian(
            5, edge_index, dir_weights
        )
        self.assertTrue(torch.isfinite(lap_weights).all())
        self.assertEqual(float(signed_deg[2].item()), 0.0)
        self.assertEqual(float(signed_deg[4].item()), 0.0)

        loss = lap_weights.pow(2).sum()
        loss.backward()
        self.assertIsNotNone(weights.grad)
        assert weights.grad is not None
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_rejects_self_loops(self) -> None:
        edge_index = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
        edge_weights = torch.tensor([1.0, -1.0], dtype=torch.float32)
        with self.assertRaises(ValueError):
            compute_signed_normalized_laplacian(2, edge_index, edge_weights)


class TestFormula7SignedGCNLayerAndEncoder(unittest.TestCase):
    """Verify Formulas (5)-(8) end-to-end against dense matrix operations."""

    def test_single_layer_matches_dense_formula7(self) -> None:
        torch.manual_seed(42)
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        weights = np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float64)
        graph = build_multicut_graph(4, edges, weights, dtype=torch.float64)

        h_in = initialize_node_features(graph.num_nodes, graph.edge_index, graph.edge_weights)
        layer = SignedGCNLayer(
            in_channels=2,
            out_channels=8,
            use_batch_norm=False,
            activation="relu",
        ).double()

        h_out = layer(h_in, graph.edge_index, graph.edge_weights)

        # Dense reference: ReLU(Linear((I + L_bar) H^(0)))
        w_mat = torch.zeros((4, 4), dtype=torch.float64)
        for (u, v), w in zip(edges.tolist(), weights.tolist()):
            w_mat[u, v] = w
            w_mat[v, u] = w
        deg = w_mat.abs().sum(dim=1)
        d_inv_sqrt = torch.diag(deg.pow(-0.5))
        l_bar = d_inv_sqrt @ w_mat @ d_inv_sqrt
        combined_ref = (torch.eye(4, dtype=torch.float64) + l_bar) @ h_in
        h_ref = torch.relu(layer.linear(combined_ref))

        self.assertTrue(torch.allclose(h_out, h_ref, atol=1e-12))

    def test_node_permutation_equivariance(self) -> None:
        torch.manual_seed(7)
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        weights = np.asarray([1.2, -0.8, 0.5, 2.1, -1.7], dtype=np.float64)
        graph = build_multicut_graph(4, edges, weights, dtype=torch.float64)

        # Permute node labels: old i -> new perm[i]
        perm = np.asarray([2, 0, 3, 1], dtype=np.int64)
        perm_edges = np.stack([perm[edges[:, 0]], perm[edges[:, 1]]], axis=1)
        perm_graph = build_multicut_graph(4, perm_edges, weights, dtype=torch.float64)

        model = EdgeRepresentationGCN(
            hidden_dim=16, num_layers=4, use_batch_norm=True
        ).double()
        model.eval()
        with torch.no_grad():
            emb_orig = model.forward_graph(graph)
            emb_perm = model.forward_graph(perm_graph)

        # emb_perm[perm[i]] should equal emb_orig[i]
        inv_perm = torch.argsort(torch.tensor(perm))
        self.assertTrue(torch.allclose(emb_perm[perm], emb_orig, atol=1e-12))
        self.assertTrue(torch.allclose(emb_orig[inv_perm], emb_perm, atol=1e-12))

    def test_batched_graphs_match_individual_forward_passes(self) -> None:
        torch.manual_seed(11)
        g1 = build_multicut_graph(
            4,
            np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int64),
            np.asarray([1.0, -2.0, 0.5, -0.3], dtype=np.float64),
            dtype=torch.float64,
        )
        g2 = build_multicut_graph(
            3,
            np.asarray([[0, 1], [1, 2], [0, 2]], dtype=np.int64),
            np.asarray([-1.5, 2.5, -0.7], dtype=np.float64),
            dtype=torch.float64,
        )
        batched = batch_multicut_graphs([g1, g2])

        model = EdgeRepresentationGCN(
            hidden_dim=16, num_layers=3, use_batch_norm=False
        ).double()
        model.eval()
        with torch.no_grad():
            e1 = model.forward_graph(g1)
            e2 = model.forward_graph(g2)
            eb = model.forward_graph(batched)

        self.assertTrue(torch.allclose(eb[: g1.num_nodes], e1, atol=1e-12))
        self.assertTrue(torch.allclose(eb[g1.num_nodes :], e2, atol=1e-12))

    def test_end_to_end_gradients_to_parameters_and_edge_weights(self) -> None:
        torch.manual_seed(3)
        edges = np.asarray([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=np.int64)
        undir_weights = torch.tensor([1.0, -1.5, 2.0, -0.5], dtype=torch.float32, requires_grad=True)
        edge_index, dir_weights = to_directed_edges(edges, undir_weights, num_nodes=4)

        model = EdgeRepresentationGCN(hidden_dim=16, num_layers=3, use_batch_norm=True)
        model.train()
        emb = model(4, edge_index, dir_weights)
        loss = emb.pow(2).mean()
        loss.backward()

        self.assertIsNotNone(undir_weights.grad)
        assert undir_weights.grad is not None
        self.assertTrue(torch.isfinite(undir_weights.grad).all())
        self.assertGreater(float(undir_weights.grad.abs().sum().item()), 0.0)

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for parameter {name}")
            assert param.grad is not None
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

    def test_ablation_modes_run_cleanly(self) -> None:
        graph = build_multicut_graph(
            4,
            np.asarray([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=np.int64),
            np.asarray([1.0, -1.0, 2.0, -2.0], dtype=np.float32),
        )
        for use_w in (True, False):
            for use_norm in (True, False):
                for use_bn in (True, False):
                    model = EdgeRepresentationGCN(
                        hidden_dim=8,
                        num_layers=2,
                        use_edge_weights=use_w,
                        use_signed_norm=use_norm,
                        use_batch_norm=use_bn,
                    )
                    out = model.forward_graph(graph)
                    self.assertEqual(out.shape, (4, 8))
                    self.assertTrue(torch.isfinite(out).all())

    def test_debug_logging_emits_formula_diagnostics(self) -> None:
        graph = build_multicut_graph(
            4,
            np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64),
            np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32),
        )
        model = EdgeRepresentationGCN(hidden_dim=16, num_layers=2, use_batch_norm=True)
        with self.assertLogs("edge_representation_gcn", level=logging.DEBUG) as cm:
            _ = model.forward_graph(graph)

        joined = "\n".join(cm.output)
        self.assertIn("[Formula 8]", joined)
        self.assertIn("[Formula 6]", joined)
        self.assertIn("[Formula 7 | t=1]", joined)
        self.assertIn("[Formula 7 | t=2]", joined)
        self.assertIn("pairwise_cos_sim", joined)

    def test_real_dataset_instances_if_present(self) -> None:
        iris_path = Path("dataset/irismp_test.npz")
        if iris_path.exists():
            graphs = load_multicut_graphs_from_npz(iris_path, limit=2)
            batched = batch_multicut_graphs(graphs)
            model = EdgeRepresentationGCN(
                hidden_dim=DEFAULT_HIDDEN_DIM,
                num_layers=DEFAULT_IRIS_DEPTH,
                use_batch_norm=True,
            )
            emb = model.forward_graph(batched)
            self.assertEqual(emb.shape, (batched.num_nodes, DEFAULT_HIDDEN_DIM))
            self.assertTrue(torch.isfinite(emb).all())

        random_path = Path("dataset/randommp_test.npz")
        if random_path.exists():
            graphs = load_multicut_graphs_from_npz(random_path, limit=2)
            batched = batch_multicut_graphs(graphs)
            model = EdgeRepresentationGCN(
                hidden_dim=DEFAULT_HIDDEN_DIM,
                num_layers=DEFAULT_RANDOM_DEPTH,
                use_batch_norm=True,
            )
            emb = model.forward_graph(batched)
            self.assertEqual(emb.shape, (batched.num_nodes, DEFAULT_HIDDEN_DIM))
            self.assertTrue(torch.isfinite(emb).all())


if __name__ == "__main__":
    unittest.main()

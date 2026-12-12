"""Unit tests for Section 3.1 Multicut Neural Network (pg 8, before Training)."""

from __future__ import annotations

import logging
from pathlib import Path
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch

from edge_representation_gcn import (
    DEFAULT_HIDDEN_DIM,
    DEFAULT_IRIS_DEPTH,
    DEFAULT_RANDOM_DEPTH,
    batch_multicut_graphs,
    build_multicut_graph,
    load_multicut_graphs_from_npz,
    to_directed_edges,
)
from multicut_neural_network import (
    ConnectedComponentLabeling,
    ConnectedComponentRounding,
    EdgeClassifierMLP,
    MulticutNeuralNetwork,
    NodeToEdgeMapping,
    map_nodes_to_edges,
)


def _assert_multicut_feasible(
    test_case: unittest.TestCase,
    num_nodes: int,
    undirected_edges: torch.Tensor,
    edge_labels: torch.Tensor,
) -> None:
    """Verify Eq. (2) feasibility: an edge is cut iff its endpoints are in different components."""

    edges_np = undirected_edges.detach().cpu().numpy()
    labels_np = edge_labels.detach().cpu().numpy()
    uncut = edges_np[labels_np == 0]
    if len(uncut) > 0:
        adj = csr_matrix(
            (np.ones(len(uncut), dtype=np.int8), (uncut[:, 0], uncut[:, 1])),
            shape=(num_nodes, num_nodes),
        )
        _, comp = connected_components(adj, directed=False, return_labels=True)
    else:
        comp = np.arange(num_nodes)

    for (u, v), y_e in zip(edges_np.tolist(), labels_np.tolist()):
        same_comp = comp[u] == comp[v]
        if y_e == 0:
            test_case.assertTrue(same_comp, f"Uncut edge ({u},{v}) spans two components")
        else:
            test_case.assertFalse(
                same_comp,
                f"Cut edge ({u},{v}) violates cycle inequality (endpoints share component {comp[u]})",
            )


class TestNodeToEdgeMapping(unittest.TestCase):
    """Verify Node-to-Edge bidirectional concatenation h_{u,v} = [h_u; h_v] in R^(2F)."""

    def test_exact_bidirectional_concatenation(self) -> None:
        h = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ],
            dtype=torch.float64,
        )
        edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)

        edge_emb = map_nodes_to_edges(h, edges)
        self.assertEqual(edge_emb.shape, (4, 6))

        expected = torch.tensor(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # (0, 1)
                [4.0, 5.0, 6.0, 7.0, 8.0, 9.0],  # (1, 2)
                [4.0, 5.0, 6.0, 1.0, 2.0, 3.0],  # (1, 0)
                [7.0, 8.0, 9.0, 4.0, 5.0, 6.0],  # (2, 1)
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.allclose(edge_emb, expected, atol=1e-12))

    def test_empty_edges(self) -> None:
        h = torch.randn(3, 8)
        edges = torch.zeros((0, 2), dtype=torch.long)
        edge_emb = NodeToEdgeMapping()(h, edges)
        self.assertEqual(edge_emb.shape, (0, 16))


class TestEdgeClassifierMLP(unittest.TestCase):
    """Verify Edge Classifier MLP f_c, bidirectional averaging, and direction invariance."""

    def test_default_architecture_and_averaging(self) -> None:
        torch.manual_seed(0)
        classifier = EdgeClassifierMLP(node_dim=128).double()
        self.assertEqual(classifier.in_dim, 256)
        self.assertEqual(classifier.hidden_dims, (256, 256))

        h = torch.randn(6, 128, dtype=torch.float64)
        edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=torch.long)
        dir_emb = map_nodes_to_edges(h, edges)

        classifier.eval()
        y_hat, details = classifier(dir_emb, return_directional=True)
        self.assertEqual(y_hat.shape, (5,))
        self.assertTrue(bool(((y_hat >= 0.0) & (y_hat <= 1.0)).all().item()))
        self.assertTrue(
            torch.allclose(
                y_hat,
                0.5 * (details["probs_uv"] + details["probs_vu"]),
                atol=1e-12,
            )
        )

    def test_exact_invariance_to_edge_endpoint_order_train_and_eval(self) -> None:
        torch.manual_seed(12)
        h = torch.randn(8, 16, dtype=torch.float64)
        edges = torch.tensor(
            [[0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]],
            dtype=torch.long,
        )
        # Flip endpoint order on an arbitrary subset of edges
        flipped = edges.clone()
        flipped[[0, 2, 5]] = flipped[[0, 2, 5]][:, [1, 0]]

        classifier = EdgeClassifierMLP(
            node_dim=16, hidden_dims=(32, 32), use_batch_norm=True
        ).double()

        for mode_train in (True, False):
            classifier.train(mode_train)
            with torch.no_grad():
                y_orig = classifier(map_nodes_to_edges(h, edges))
                y_flip = classifier(map_nodes_to_edges(h, flipped))
            self.assertTrue(
                torch.allclose(y_orig, y_flip, atol=1e-12),
                f"Direction invariance failed with training={mode_train}",
            )


class TestConnectedComponentRounding(unittest.TestCase):
    """Verify message-passing CCL and cycle-feasibility rounding f_r."""

    def test_triangle_single_cut_edge_is_reinstated(self) -> None:
        # Triangle 0-1-2: cut only edge (0,2) -> infeasible cycle! Must be reinstated to 0.
        edges = torch.tensor([[0, 1], [1, 2], [0, 2]], dtype=torch.long)
        probs = torch.tensor([0.1, 0.2, 0.9], dtype=torch.float32)

        rounder = ConnectedComponentRounding(threshold=0.5)
        result = rounder(3, edges, probs)

        self.assertEqual(result.raw_labels.tolist(), [0, 0, 1])
        self.assertEqual(result.feasible_labels.tolist(), [0, 0, 0])
        self.assertEqual(result.reinstated_mask.tolist(), [False, False, True])
        self.assertEqual(result.num_reinstated, 1)
        self.assertEqual(result.num_components, 1)
        self.assertEqual(result.component_ids.tolist(), [0, 0, 0])
        _assert_multicut_feasible(self, 3, edges, result.feasible_labels)

    def test_triangle_two_cut_edges_stays_feasible(self) -> None:
        # Triangle 0-1-2: keep (0,1), cut (1,2) and (0,2) -> 2 clusters {0,1} and {2}.
        edges = torch.tensor([[0, 1], [1, 2], [0, 2]], dtype=torch.long)
        probs = torch.tensor([0.1, 0.8, 0.9], dtype=torch.float32)

        rounder = ConnectedComponentRounding(threshold=0.5)
        result = rounder(3, edges, probs)

        self.assertEqual(result.raw_labels.tolist(), [0, 1, 1])
        self.assertEqual(result.feasible_labels.tolist(), [0, 1, 1])
        self.assertEqual(result.num_reinstated, 0)
        self.assertEqual(result.num_components, 2)
        self.assertEqual(result.component_ids[0].item(), result.component_ids[1].item())
        self.assertNotEqual(result.component_ids[0].item(), result.component_ids[2].item())
        _assert_multicut_feasible(self, 3, edges, result.feasible_labels)

    def test_long_cycle_single_cut_reinstated_and_exact_threshold_boundary(self) -> None:
        # 5-cycle: 0-1-2-3-4-0, edge (4,0) has probability exactly 0.5 -> raw cut,
        # but path 0-1-2-3-4 keeps endpoints connected -> reinstated to 0.
        edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]], dtype=torch.long)
        probs = torch.tensor([0.4999, 0.1, 0.2, 0.3, 0.5], dtype=torch.float32)

        rounder = ConnectedComponentRounding(threshold=0.5)
        result = rounder(5, edges, probs)

        self.assertEqual(result.raw_labels.tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(result.feasible_labels.tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(result.num_reinstated, 1)
        self.assertEqual(result.num_components, 1)
        self.assertGreaterEqual(result.ccl_iterations, 4)

    def test_ccl_matches_scipy_on_random_graphs(self) -> None:
        rng = np.random.default_rng(123)
        ccl = ConnectedComponentLabeling()
        rounder = ConnectedComponentRounding(threshold=0.5)

        for trial in range(10):
            num_nodes = int(rng.integers(15, 50))
            u = rng.integers(0, num_nodes, size=num_nodes * 2)
            v = rng.integers(0, num_nodes, size=num_nodes * 2)
            valid = u != v
            pairs = np.unique(
                np.stack([np.minimum(u[valid], v[valid]), np.maximum(u[valid], v[valid])], axis=1),
                axis=0,
            )
            edges_t = torch.as_tensor(pairs, dtype=torch.long)
            probs_t = torch.as_tensor(rng.uniform(0.0, 1.0, size=len(pairs)), dtype=torch.float32)

            result = rounder(num_nodes, edges_t, probs_t)
            _assert_multicut_feasible(self, num_nodes, edges_t, result.feasible_labels)

            # Verify component partition matches scipy connected_components identically
            uncut_np = pairs[result.raw_labels.numpy() == 0]
            if len(uncut_np) > 0:
                adj = csr_matrix(
                    (np.ones(len(uncut_np), dtype=np.int8), (uncut_np[:, 0], uncut_np[:, 1])),
                    shape=(num_nodes, num_nodes),
                )
                n_comp_ref, labels_ref = connected_components(
                    adj, directed=False, return_labels=True
                )
            else:
                n_comp_ref = num_nodes
                labels_ref = np.arange(num_nodes)

            self.assertEqual(result.num_components, int(n_comp_ref), f"Trial {trial}")
            comp_np = result.component_ids.numpy()
            # Two nodes share a component in CCL iff they share a component in scipy
            same_ccl = comp_np[:, None] == comp_np[None, :]
            same_ref = labels_ref[:, None] == labels_ref[None, :]
            self.assertTrue(np.array_equal(same_ccl, same_ref), f"Trial {trial}")

            # Direct CCL call check
            direct_ids, _ = ccl(num_nodes, edges_t[result.raw_labels == 0])
            self.assertTrue(torch.equal(direct_ids, result.component_ids))


class TestMulticutNeuralNetworkEndToEnd(unittest.TestCase):
    """Verify full Section 3.1 model y = f_r(f_c(f_e(G, w)))."""

    def test_end_to_end_gradients_and_train_eval_rounding_defaults(self) -> None:
        torch.manual_seed(5)
        edges = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64)
        undir_edges_t = torch.as_tensor(edges, dtype=torch.long)
        undir_weights = torch.tensor(
            [1.0, 1.0, -1.0, 2.0, -2.0], dtype=torch.float32, requires_grad=True
        )
        edge_index, dir_weights = to_directed_edges(edges, undir_weights, num_nodes=4)

        model = MulticutNeuralNetwork(
            hidden_dim=16, num_layers=3, mlp_hidden_dims=(32, 32), use_batch_norm=True
        )

        # In train mode, default round_solution=None skips rounding and preserves autograd
        model.train()
        out_train = model(4, edge_index, dir_weights, undir_edges_t)
        self.assertIsNone(out_train.rounding)
        self.assertEqual(out_train.probabilities.shape, (5,))
        self.assertTrue(out_train.probabilities.requires_grad)

        target = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
        loss = torch.nn.functional.binary_cross_entropy(out_train.probabilities, target)
        loss.backward()

        self.assertIsNotNone(undir_weights.grad)
        assert undir_weights.grad is not None
        self.assertTrue(torch.isfinite(undir_weights.grad).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad for {name}")
            assert param.grad is not None
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

        # In eval mode, default round_solution=None automatically runs rounding
        model.eval()
        with torch.no_grad():
            out_eval = model(
                4,
                edge_index,
                dir_weights.detach(),
                undir_edges_t,
                undirected_edge_weights=undir_weights.detach(),
            )
        self.assertIsNotNone(out_eval.rounding)
        assert out_eval.feasible_labels is not None
        _assert_multicut_feasible(self, 4, undir_edges_t, out_eval.feasible_labels)

    def test_debug_logging_emits_all_section31_stages(self) -> None:
        torch.manual_seed(0)
        graph = build_multicut_graph(
            4,
            np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], dtype=np.int64),
            np.asarray([1.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32),
        )
        model = MulticutNeuralNetwork(
            hidden_dim=16, num_layers=2, mlp_hidden_dims=(32, 32), use_batch_norm=True
        )
        model.eval()

        with self.assertLogs(level=logging.DEBUG) as cm:
            with torch.no_grad():
                _ = model.forward_graph(graph, round_solution=True)

        joined = "\n".join(cm.output)
        self.assertIn("[Formula 8]", joined)
        self.assertIn("[Formula 6]", joined)
        self.assertIn("[Formula 7 | t=1]", joined)
        self.assertIn("[Node-to-Edge]", joined)
        self.assertIn("[Edge Classifier f_c]", joined)
        self.assertIn("[CCL Message Passing]", joined)
        self.assertIn("[Rounding f_r]", joined)
        self.assertIn("objective c(y_raw)=", joined)

    def test_real_dataset_instances_feasible_if_present(self) -> None:
        iris_path = Path("dataset/irismp_test.npz")
        if iris_path.exists():
            graphs = load_multicut_graphs_from_npz(iris_path, limit=2)
            batched = batch_multicut_graphs(graphs)
            model = MulticutNeuralNetwork(
                hidden_dim=DEFAULT_HIDDEN_DIM,
                num_layers=DEFAULT_IRIS_DEPTH,
                use_batch_norm=True,
            )
            model.eval()
            with torch.no_grad():
                out = model.forward_graph(batched, round_solution=True)
            assert batched.undirected_edges is not None
            assert out.feasible_labels is not None
            self.assertEqual(out.probabilities.shape, (batched.undirected_edges.shape[0],))
            _assert_multicut_feasible(
                self, batched.num_nodes, batched.undirected_edges, out.feasible_labels
            )

        random_path = Path("dataset/randommp_test.npz")
        if random_path.exists():
            graphs = load_multicut_graphs_from_npz(random_path, limit=2)
            batched = batch_multicut_graphs(graphs)
            model = MulticutNeuralNetwork(
                hidden_dim=DEFAULT_HIDDEN_DIM,
                num_layers=DEFAULT_RANDOM_DEPTH,
                use_batch_norm=True,
            )
            model.eval()
            with torch.no_grad():
                out = model.forward_graph(batched, round_solution=True)
            assert batched.undirected_edges is not None
            assert out.feasible_labels is not None
            self.assertEqual(out.probabilities.shape, (batched.undirected_edges.shape[0],))
            _assert_multicut_feasible(
                self, batched.num_nodes, batched.undirected_edges, out.feasible_labels
            )


if __name__ == "__main__":
    unittest.main()

"""Deterministic protocol checks. No dataset loaders, GNN training or inference."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from attacks import detection_cutoff, OutlierDetector, prune
from baselines import REGISTRY, common
from cis import OuterConvergence, Regions, StreamingMoments, moments, wasserstein_squared
from convert_reddit import adjacency, class_id
from experiment import EXPERIMENTS, dispatch, validate_task
from experiments.native_tasks import GraphRegion, GraphView, _top_five_percent, incident_features
from experiments.task_verify import InducedGraphs, hits_at_50, induced_link, non_edges, pair_keys
from experiments.validity import population_graphs
from mixed_data import load_mixed
from node_models import ENCODERS, NodeService, role_config
from pipeline import (add_arguments, build_stable_regions, initial_prompt, select_hard_nodes,
                      load_data, prompt_loss, released_graph, run_pipeline, verify_black_box)
from protocol_config import ENCODER_NAMES
from run_experiments import SEEDS, aggregate, build_grid, rates
from sampling import Neighborhood, local_queries
from verification import (CONFIRMED, REJECTED, _trial_stats, classify_verdict, compute_mmd,
                          evaluate_populations, matched_threshold, model_seed, permutation_test,
                          verify_outputs)


def config(*args):
    p = argparse.ArgumentParser()
    add_arguments(p)
    return p.parse_args(args)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_command_line_help(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        help_text = parser.format_help()
        self.assertIn('--matched_fpr', help_text)
        self.assertIn('5%', help_text)

    def test_defaults(self):
        cfg = config()
        self.assertEqual((cfg.model, cfg.split, cfg.prompt_init), ('GCN', 'paper', 'mean'))
        self.assertEqual((cfg.num_layer, cfg.hidden, cfg.dropout), (2, 256, 0.5))
        self.assertEqual((cfg.epochs, cfg.surrogate_epochs, cfg.outer_epochs, cfg.n_inner),
                         (200, 200, 200, 10))
        self.assertEqual((cfg.train_lr, cfg.prompt_lr, cfg.cis_lr, cfg.weight_decay),
                         (3e-3, 1e-4, 1e-3, 5e-4))
        self.assertEqual((cfg.total_select, cfg.tau_s, cfg.tau_d, cfg.K_hop), (200, .7, .3, 2))
        self.assertEqual((cfg.beta, cfg.gamma, cfg.zeta, cfg.sigma, cfg.alpha, cfg.n_perm),
                         (10, 10, 2, 1, .05, 1000))
        self.assertIsNone(cfg.label_threshold)
        self.assertEqual((cfg.n_positive, cfg.n_clean, cfg.n_trials), (10, 10, 100))
        self.assertEqual(SEEDS, list(range(5)))

    def test_dataset_splits_using_fixed_masks(self):
        ids = torch.arange(10)
        train, val, test = ids < 5, (ids >= 5) & (ids < 7), ids >= 7
        raw = Data(x=ids[:, None].float(), y=ids % 2, train_mask=train, val_mask=val, test_mask=test)
        for name, loader in [('Cora', 'pipeline.Planetoid'), ('Flickr', 'pipeline.Flickr'),
                             ('Reddit', 'torch_geometric.datasets.Reddit2'),
                             ('Roman-empire', 'torch_geometric.datasets.HeterophilousGraphDataset')]:
            with self.subTest(dataset=name), patch(loader) as constructor:
                sample = raw.clone()
                if name == 'Roman-empire':
                    for key in ('train_mask', 'val_mask', 'test_mask'):
                        sample[key] = torch.stack((raw[key], ~raw[key]), 1)
                constructor.return_value.__getitem__.return_value = sample
                constructor.return_value.num_classes = 2
                graph, classes, dim = load_data(config('--dataset', name), 'cpu')
                self.assertEqual((classes, dim), (2, 1))
                masks = torch.stack((graph.train_mask, graph.val_mask, graph.test_mask))
                self.assertTrue((masks.sum(0) == 1).all())
                if name in ('Cora', 'Flickr'):
                    self.assertEqual(masks.sum(1).tolist(), [6, 2, 2])
                else:
                    torch.testing.assert_close(masks, torch.stack((train, val, test)))

    def test_mixed_graph_has_disjoint_labels_nodes_and_edges(self):
        left = Data(x=torch.tensor([[1., 2.], [3., 4.]]), y=torch.tensor([0, 1]),
                    edge_index=torch.tensor([[0, 1], [1, 0]]))
        right = Data(x=torch.tensor([[5.], [6.]]), y=torch.tensor([0, 1]),
                     edge_index=torch.tensor([[0, 1], [1, 0]]))
        with patch('mixed_data.os.makedirs'), patch('mixed_data.os.path.exists', return_value=False), \
                patch('mixed_data._load_part', side_effect=[(left, 2), (right, 2)]), \
                patch('mixed_data.torch.save'):
            graph, classes = load_mixed('Cora-P', None, 'cpu')
        self.assertEqual(classes, 4)
        self.assertEqual(graph.y.tolist(), [0, 1, 2, 3])
        self.assertEqual(graph.x[-2:].tolist(), [[5., 0.], [6., 0.]])
        self.assertEqual(graph.edge_index.tolist(), [[0, 1, 2, 3], [1, 0, 3, 2]])

    def test_sparse_reddit_conversion_helpers(self):
        self.assertEqual(class_id([0, 1, 0]), 1)
        self.assertEqual(class_id([9]), 9)
        with self.assertRaises(ValueError):
            class_id([1, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'edges.txt'
            path.write_text('# comment\na b c\nb a\n', encoding='utf-8')
            graph = adjacency(path, {'a': 0, 'b': 1, 'c': 2})
            self.assertEqual(graph.format, 'csr')
            self.assertEqual(graph.nnz, 4)
            self.assertEqual((graph != graph.T).nnz, 0)

    def test_sum_loss_and_private_release(self):
        labels = torch.tensor([[0., 0.], [0., 0.]])
        loss = prompt_loss(labels, torch.tensor([0, 1]), labels[:1], torch.tensor([1]), 10)
        self.assertAlmostEqual(float(loss), 12 * np.log(2), places=5)
        source = Data(x=labels, y=torch.tensor([0, 1]), train_mask=torch.tensor([True, False]),
                      val_mask=torch.tensor([False, False]), test_mask=torch.tensor([False, True]))
        features = torch.tensor([[.1, .9]], requires_grad=True)
        output = released_graph(source, torch.tensor([[0, 2], [2, 0]]), features)
        self.assertEqual(output.y.tolist(), [0, 1, -1])
        torch.testing.assert_close(output.x[:2], source.x)
        self.assertFalse(output.x.requires_grad)
        self.assertFalse(any(key in output for key in ('prompt', 'hard_mask', 'pseudo_labels')))
        self.assertEqual(output.num_original, 2)
        for key in ('train_mask', 'val_mask', 'test_mask'):
            torch.testing.assert_close(output[key][:2], source[key])
            self.assertFalse(output[key][-1])

    def test_ema_statistics(self):
        ema = StreamingMoments(momentum=.9)
        ema.update(torch.tensor([[0.], [2.]]))
        ema.update(torch.tensor([[3.], [7.]]))
        mean, cov = ema.get()
        torch.testing.assert_close(mean, torch.tensor([1.4]))
        torch.testing.assert_close(cov, torch.tensor([[1.3]]))

    def test_configuration_and_validation_routing(self):
        self.assertEqual(set(ENCODERS), set(ENCODER_NAMES))
        cfg = config('--tune_ablation', '--region_mode', 'random')
        with patch('experiments.tune.select_weights', return_value=(.9, .1, 1)), \
                patch('pipeline.build_perturbation') as build, \
                patch('pipeline.evaluate_protection', return_value=dict(
                    vsr=1., fpr=0., car=.5, threshold=.8, timing={})):
            result = run_pipeline(cfg)
            chosen = build.call_args.args[0]
            self.assertEqual((chosen.beta, chosen.gamma), (.1, 1))
            self.assertFalse(chosen.tune_ablation)
            self.assertEqual(result['selection']['validation_accuracy'], .9)
            self.assertTrue(result['config']['tune_ablation'])
            self.assertEqual(cfg.beta, 10)
        with self.assertRaises(ValueError):
            dispatch(config('--method', 'gprompt-g', '--tune_ablation'))

    def test_local_calibration_seeds_and_architecture(self):
        cfg = config('--surrogate_model', 'GAT', '--suspect_model', 'GIN')
        self.assertEqual(role_config(cfg, 'calibration').model, 'GAT')
        self.assertEqual(role_config(cfg, 'legal').model, 'GAT')
        self.assertEqual(role_config(cfg, 'clean').model, 'GIN')
        roles = ('legal', 'protected', 'clean', 'independent', 'partial', 'calibration')
        ids = [model_seed(s, r, i) for s in SEEDS for r in roles for i in range(20)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_class_balance_and_exhausted_quota(self):
        logits = torch.tensor([[.1, 0.], [1., 0.], [2., 0.], [5., 0.], [0., 1.]])
        hard, pseudo = select_hard_nodes(logits, torch.tensor([False, True, True, True, True]), 3)
        self.assertEqual(set(hard.tolist()), {1, 2, 4})
        self.assertTrue(torch.equal(pseudo, logits.argmax(1)))

    def test_dual_and_unified_amplification_preserve_cis(self):
        x = torch.tensor([[1., 2.], [4., 5.], [3., 6.], [8., 9.]])
        mask = torch.tensor([False, True, False])
        dual = initial_prompt(config(), x[:3], mask)
        expected = torch.tensor([[4., 16.], [32., 50.], [12., 48.], [8., 9.]])
        torch.testing.assert_close(dual(x, mask, zeta=2), expected)
        shared = initial_prompt(config(), x[:3], mask, 'unified')
        self.assertEqual(tuple(shared.P.shape), (1, 2))
        torch.testing.assert_close(shared(x, mask, zeta=2)[:3], 2 * x[:3] * x[:3].mean(0))
        order = torch.tensor([0, 3, 1, 2])
        out = dual(x[order], torch.tensor([False, False, True, False]), zeta=2,
                   original_mask=order != 3)
        torch.testing.assert_close(out, expected[order])

    def test_stable_regions_and_connectivity(self):
        edges = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]])
        emb = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
        groups = build_stable_regions(config(), 'cpu', edges, emb, torch.tensor([0]), 4)
        self.assertEqual(set(groups[0].tolist()), {0, 1, 2})
        regions = Regions(groups.values(), 4, 3)
        arcs = set(map(tuple, regions.edges.T.tolist()))
        self.assertEqual(len(arcs), 2 * (3 + 3 * 3))
        self.assertTrue(all((v, u) in arcs for u, v in arcs))
        self.assertTrue(all(a != b for a, b in arcs))
        torch.testing.assert_close(regions.means(emb), emb[:3].mean(0, keepdim=True))

    def test_population_moments_and_gaussian_distance(self):
        x = torch.tensor([[-1., 0.], [1., 0.]], dtype=torch.float64)
        y = torch.tensor([[1., 0.], [5., 0.]], dtype=torch.float64)
        self.assertAlmostEqual(wasserstein_squared(y, moments(x)).item(), 10.0, places=8)
        self.assertAlmostEqual(wasserstein_squared(y[:1], moments(x)).item(), 2.0, places=8)
        stream = StreamingMoments()
        stream.update(x)
        stream.update(y[:1])
        for observed, expected in zip(stream.get(), moments(torch.cat((x, y[:1])))):
            torch.testing.assert_close(observed, expected)

    def test_gaussian_covariances_with_different_eigenvectors(self):
        # For a 2x2 PSD matrix, tr(sqrt(A)) = sqrt(tr(A) + 2 sqrt(det(A))).
        x = torch.tensor([[1., 5.], [2., 0.], [3., 1.]], dtype=torch.float64)
        y = torch.tensor([[2., 1.], [1., 0.], [5., 2.]], dtype=torch.float64)
        u, a = moments(x)
        v, b = moments(y)
        product = a @ b
        cross = torch.sqrt(product.trace() + 2 * product.det().sqrt())
        expected = (u - v).square().sum() + a.trace() + b.trace() - 2 * cross
        torch.testing.assert_close(wasserstein_squared(y, (u, a)), expected)
        torch.testing.assert_close(wasserstein_squared(x, (v, b)), expected)

    def test_rank_deficient_wasserstein_derivative(self):
        x = torch.tensor([[-1., 0.], [1., 0.]], requires_grad=True)
        y = torch.tensor([[0., 1.], [0., 3.], [0., 2.]], requires_grad=True)
        grad = torch.autograd.grad(wasserstein_squared(y, moments(x)), (x, y))
        self.assertTrue(all(torch.isfinite(g).all() for g in grad))

    def test_fanouts_and_ordered_local_queries(self):
        edges = torch.stack((torch.arange(1, 22), torch.zeros(21, dtype=torch.long)))
        sampler = Neighborhood(edges, 22)
        b = sampler.sample(torch.tensor([0]), np.random.default_rng(0))
        self.assertEqual(b.edges.size(1), 15)
        self.assertEqual(len(b.nodes.unique()), 16)
        graph = Data(x=torch.zeros(201, 1), edge_index=torch.tensor([[200, 0, 1], [0, 200, 0]]))
        queries = list(local_queries(graph, torch.arange(200), 200, 0))
        self.assertEqual(len(queries), 4)
        self.assertEqual(torch.cat([ids[pos] for ids, _, pos, _, _ in queries]).tolist(),
                         list(range(200)))
        ids, _, pos, hard, original = queries[0]
        self.assertTrue(hard[pos].all())
        self.assertEqual(int(hard.sum()), 50)
        self.assertTrue((~original[ids == 200]).all())
        self.assertEqual(int((ids == 200).sum()), 1)

    def test_binary_decision_boundaries(self):
        self.assertEqual(classify_verdict(.75, .051, .05, .75), CONFIRMED)
        for agreement, p in ((.75, .05), (.74, .051), (.74, .049)):
            self.assertEqual(classify_verdict(agreement, p, .05, .75), REJECTED)
        self.assertEqual(classify_verdict(.1, .051, .05, None, 'mmd'), CONFIRMED)
        labels = np.array([0, 1, 1, 0])
        label = verify_outputs(labels, np.array([1, 1, 1, 0]), config('--criterion', 'label'), .75)
        self.assertIsNone(label['p'])
        self.assertEqual(label['verdict'], CONFIRMED)

    def test_reused_kernel_and_ties(self):
        a = np.array([[1., 0.], [.3, .7]])
        b = np.array([[.2, .8], [.1, .9]])
        mmd, _ = permutation_test(a, b, 4, rng=np.random.default_rng(0))
        self.assertAlmostEqual(mmd, compute_mmd(a, b))
        self.assertEqual(permutation_test(a, a, 4, rng=np.random.default_rng(0))[1], 1.0)

    def test_permutation_counts_greater_and_ties_with_denominator_b(self):
        class Shuffles:
            def __init__(self):
                self.orders = iter([[0, 1, 2, 3], [2, 3, 0, 1], [0, 2, 1, 3], [0, 3, 1, 2]])

            def permutation(self, values):
                return values[next(self.orders)]

        _, p = permutation_test(np.zeros((2, 1)), np.ones((2, 1)), 4, rng=Shuffles())
        self.assertEqual(p, .5)

    def test_matched_threshold_respects_joint_gate(self):
        stats = [{'agreement': i / 20, 'p': 1.} for i in range(20)]
        stats[-1]['p'] = .05
        t = matched_threshold(stats, .05)
        self.assertEqual(sum(s['agreement'] >= t and s['p'] > .05 for s in stats), 1)

    def test_independent_and_partial_graphs(self):
        ids = torch.arange(16)
        data = Data(x=ids[:, None], y=ids % 2, edge_index=torch.stack((ids, ids.roll(1))),
                    train_mask=ids < 10, val_mask=(ids >= 10) & (ids < 13), test_mask=ids >= 13)
        a, b, half = population_graphs(data)
        sa, sb, partial = [set(g.x.flatten().tolist()) for g in (a, b, half)]
        self.assertFalse(sa & sb)
        self.assertEqual(len(sa & partial), 4)
        self.assertEqual(len(sb & partial), 4)
        for graph in (a, b, half):
            self.assertEqual(graph.num_nodes, 8)
            self.assertTrue((graph.edge_index < graph.num_nodes).all())

    def test_prune_and_od_removal(self):
        graph = Data(x=torch.tensor([[1., 0.], [0., 1.], [0., 1.]]), y=torch.arange(3),
                     edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]))
        self.assertEqual(prune(graph, .5).edge_index.tolist(), [[1, 2], [2, 1]])
        detector = object.__new__(OutlierDetector)
        detector.threshold = .5
        detector.errors = lambda x, edges: torch.tensor([1., .5, .1])
        kept, mapping = detector.filter(graph.x, graph.edge_index, graph.y)
        self.assertEqual(mapping.tolist(), [-1, 0, 1])
        self.assertEqual(kept.edge_index.tolist(), [[0, 1], [1, 0]])
        self.assertEqual(kept.y.tolist(), [1, 2])

    def test_car_keeps_removed_nodes_in_the_full_denominator(self):
        clean = Data(y=torch.tensor([1, 0, 1, 1]))
        graph = Data(x=torch.zeros(3, 1), edge_index=torch.empty((2, 0), dtype=torch.long))
        fixed = torch.tensor([[1., 0.], [0., 1.]])
        service = NodeService(None, lambda _: (fixed, None), graph,
                              mapping=torch.tensor([0, 1, -1, 2]))
        with patch('node_models.encode_nodes', return_value=None) as readout:
            car = service.accuracy(config(), clean, torch.tensor([1, 2, 3]))
        self.assertEqual(readout.call_args.args[-1].tolist(), [1, 2])
        self.assertAlmostEqual(car, 2. / 3.)

    def test_rigbd_cutoff(self):
        detection = detection_cutoff(torch.tensor([.2, .9, .8, .6]),
                                     torch.tensor([0, 2, 1, 0, -1]), torch.arange(4))
        self.assertEqual(detection.target, 2)
        self.assertEqual(detection.suspicious.nonzero().flatten().tolist(), [1])

    def test_native_primitives(self):
        self.assertEqual(len(_top_five_percent(torch.arange(4000))), 200)
        g = Data(num_nodes=4, edge_index=torch.tensor([[0, 1], [1, 2]]),
                 edge_attr=torch.tensor([[1., 2.], [3., 4.]]))
        torch.testing.assert_close(incident_features(g),
                                   torch.tensor([[1., 2.], [2., 3.], [3., 4.], [0., 0.]]))
        held_out = torch.tensor([[0, 2, 3], [1, 1, 2]])
        pairs = non_edges(6, held_out, 8)
        self.assertFalse(set(pair_keys(held_out, 6).tolist()) & set(pair_keys(pairs, 6).tolist()))
        self.assertEqual(pair_keys(pairs, 6).unique().numel(), 8)

    def test_adaptive_trigger_size(self):
        data = Data(x=torch.zeros(3, 1), y=torch.arange(3), edge_index=torch.empty(2, 0, dtype=torch.long))
        rows = torch.arange(6.).reshape(2, 3, 1)
        graph, nodes = common.inject_trigger(data, torch.tensor([0, 2]), rows,
                                             torch.tensor([[0, 1], [1, 0]]), 1)
        self.assertEqual(len(nodes), 6)
        torch.testing.assert_close(graph.x[3:], rows.flatten(0, 1))
        self.assertTrue(torch.equal(data.y, torch.arange(3)))

    def test_rate_denominators_and_sample_sd(self):
        self.assertEqual(rates({'decision_suspect': False, 'decision_clean': [False, False]}), (0., 0.))
        rows = [dict(config={'seed': i}, method='ours', vsr=v, fpr=.2, car=.8)
                for i, v in enumerate([0., 1.])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'summary.csv'
            aggregate(rows + [rows[-1]], path)
            with path.open(newline='') as handle:
                total = next(csv.DictReader(handle))
            self.assertEqual(total['n_runs'], '2')
            self.assertAlmostEqual(float(total['VSR']), .5)
            self.assertAlmostEqual(float(total['VSR_std']), 2 ** -.5)

    def test_black_box_response_formats(self):
        mask = torch.tensor([True, False, True])
        x = torch.tensor([[1., 1.], [3., 4.], [2., 3.], [7., 8.]])
        graph = Data(x=x, edge_index=torch.empty((2, 0), dtype=torch.long))
        P = SimpleNamespace(perturbed_data=graph, prompt=initial_prompt(config(), x[:3], mask),
                            hard_mask=mask, hard_nodes=torch.tensor([0, 2]), num_orig=3)
        fixed = torch.tensor([[1., 2.], [2., 1.]])

        def reference(features, edges, ids):
            torch.testing.assert_close(features[-1], x[-1])
            return fixed.softmax(1)

        cfg = config('--n_perm', '4', '--label_threshold', '1.0')
        by_logits = verify_black_box(cfg, P, reference, lambda *args: fixed, output='logits')
        by_labels = verify_black_box(cfg, P, reference, lambda *args: [1, 0], output='labels')
        self.assertEqual(by_logits['p'], 1.)
        self.assertIsNone(by_labels['p'])
        self.assertEqual(by_labels['verdict'], CONFIRMED)
        self.assertEqual(cfg.criterion, 'full')

    def test_calibration_uses_only_fixed_clean_records(self):
        # The callbacks return literal label lists. There is no neural network here.
        fixed = {'legal': [[1, 1, 1, 1]], 'protected': [[1, 1, 1, 1], [0, 0, 0, 0]],
                 'calibration': [[1, 0, 0, 0], [1, 1, 1, 0]], 'clean': [[1, 1, 0, 0]]}
        cfg = config('--calib_seeds', '2', '--criterion', 'label', '--n_trials', '1',
                     '--n_positive', '2', '--n_clean', '1')
        result = evaluate_populations(cfg, lambda role, i: fixed[role][i], lambda value: value)
        self.assertAlmostEqual(result['threshold'], .70)
        self.assertEqual(result['vsr'], .5)
        self.assertEqual(result['fpr'], 0.)
        self.assertEqual(result['calibration']['n_scores'], 2)

    def test_scalar_calibration_uses_one_score_per_model(self):
        cfg = config('--calib_seeds', '2', '--matched_fpr', '--n_trials', '3',
                     '--n_positive', '1', '--n_clean', '1')
        scores = {'legal': [1.], 'protected': [.9], 'calibration': [.2, .8], 'clean': [.3]}
        records = lambda role, i: [scores[role][i]] * 4
        out = evaluate_populations(cfg, records, lambda row: row,
                                   scalar_score=lambda r, s, ids: s[ids].mean())
        self.assertEqual(out['calibration']['n_scores'], 2)
        self.assertAlmostEqual(out['threshold'], .77)
        self.assertEqual(out['populations']['protected'][0]['confirmed'], 3)
        self.assertEqual(out['populations']['clean'][0]['confirmed'], 0)

    def test_induced_edge_split_is_shared(self):
        ids = torch.arange(12)
        edges = torch.stack((ids, ids.roll(1)))
        data = Data(x=ids[:, None].float(), edge_index=torch.cat((edges, edges.flip(0)), 1))
        protected = Data(x=torch.arange(13.)[:, None],
                         edge_index=torch.cat((data.edge_index, torch.tensor([[0, 12], [12, 0]])), 1))
        P = SimpleNamespace(data=data, perturbed_data=protected, num_orig=12,
                            hard_mask=torch.ones(12, dtype=torch.bool))
        a = induced_link(config(), P)
        torch.manual_seed(12)
        b = induced_link(config(), P)
        torch.testing.assert_close(a.clean.edge_label_index, b.protected.edge_label_index)
        self.assertEqual(a.clean.edge_label.numel(), 2 * int(.8 * 12))
        self.assertEqual(int(a.clean.edge_label.sum()), int(.8 * 12))
        train_keys = set(pair_keys(a.clean.edge_label_index, 12).tolist())
        self.assertFalse(train_keys & set(pair_keys(a.query, 12).tolist()))
        self.assertEqual(a.protected.edge_index.size(1) - a.clean.edge_index.size(1), 2)

    def test_native_graph_regions_and_incident_features(self):
        raw = Data(num_nodes=3, y=torch.tensor([[1]]), edge_index=torch.tensor([[0, 1], [1, 2]]),
                   edge_attr=torch.tensor([[1., 2.], [3., 4.]]))
        plan = GraphRegion(0, torch.tensor([0, 1]), torch.tensor([[0, 3], [3, 0]]),
                           torch.tensor([1.5, 2.5]), 0)
        rows = torch.tensor([[[5., 6.]]], requires_grad=True)
        view = GraphView([raw, raw], [0, 1], True, plans={1: plan}, features=rows)
        self.assertEqual(view[0].num_nodes, 3)
        marked = view[1]
        self.assertEqual(marked.num_nodes, 4)
        self.assertEqual(marked.hard_mask.tolist(), [True, True, False, False])
        self.assertEqual(marked.original_mask.tolist(), [True, True, True, False])
        self.assertEqual(marked.pseudo.item(), 0)
        self.assertEqual(marked.y.item(), 1)
        torch.testing.assert_close(torch.autograd.grad(marked.x.sum(), rows)[0], torch.ones_like(rows))
        self.assertIsNone(raw.x)

    def test_induced_graph_retains_center_and_attached_nodes(self):
        src = torch.arange(1, 9)
        star = torch.stack((src, torch.zeros_like(src)))
        graph = Data(x=torch.arange(9.)[:, None], y=torch.arange(9),
                     edge_index=torch.cat((star, star.flip(0)), 1))
        P = SimpleNamespace(data=graph, perturbed_data=graph, num_orig=7, hard_mask=torch.arange(7) == 0)
        view = InducedGraphs(config('--min_graph_size', '2', '--max_graph_size', '5'), P, True)
        g = view[0]
        self.assertEqual(g.num_nodes, 5)
        self.assertEqual(g.x[:3, 0].tolist(), [0., 7., 8.])
        self.assertEqual(g.original_mask.tolist(), [True, False, False, True, True])

    def test_hits_at_50_shared_negatives(self):
        self.assertEqual(hits_at_50(torch.tensor([1., 0., -2., 51.]), torch.arange(50.)), .5)

    def test_local_queries_keep_induced_cis_edges_and_only_one_hard_center(self):
        u = torch.tensor([0, 0, 1, 2, 1])
        v = torch.tensor([1, 2, 2, 3, 3])
        edges = torch.cat((torch.stack((u, v)), torch.stack((v, u))), dim=1)
        graph = Data(x=torch.zeros(4, 1), edge_index=edges)
        nodes, local, centers, hard, orig = next(local_queries(graph, torch.tensor([0, 1]), 2, 1))
        self.assertEqual(nodes[centers].tolist(), [0, 1])
        self.assertEqual(int(hard.sum()), 2)
        self.assertEqual(int(orig.sum()), 4)
        self.assertTrue(((local[0] < 4) == (local[1] < 4)).all())
        for offset in (0, 4):
            selected = local[:, (local[0] >= offset) & (local[0] < offset + 4)]
            self.assertEqual(set(map(tuple, nodes[selected].T.tolist())), set(map(tuple, edges.T.tolist())))

    def test_decision_controls_share_the_same_subsets(self):
        base = np.arange(20)
        selections = {}

        def collect(a, b, cfg, rng, **kwargs):
            selections.setdefault(cfg.criterion, []).append(a.tolist())
            if cfg.criterion == 'full':
                rng.permutation(20)
            return {}

        with patch('verification.compare_outputs', side_effect=collect):
            for criterion in ('label', 'full'):
                cfg = config('--criterion', criterion, '--n_trials', '4')
                _trial_stats(cfg, base, base, np.random.default_rng(1), None)
        self.assertEqual(selections['label'], selections['full'])
        self.assertEqual(len(set(selections['full'][0])), 16)

    def test_outer_stopping_only_after_consecutive_stable_steps(self):
        stop = OuterConvergence(config('--convergence_patience', '2'))
        results = [stop.update(torch.tensor(v)) for v in (3., 3., 1., 1., 1.)]
        self.assertEqual(results, [False, False, False, False, True])
        self.assertEqual(stop.steps, 5)
        fixed = OuterConvergence(config('--convergence_tol', '0'))
        self.assertFalse(any(fixed.update(torch.tensor(1.)) for _ in range(10)))

    def test_configuration_coverage(self):
        methods = {*REGISTRY, *EXPERIMENTS, 'ours'}
        for row in build_grid('all'):
            self.assertIn(row['method'], methods)
            validate_task(argparse.Namespace(**row))
        with self.assertRaises(ValueError):
            validate_task(config('--task', 'graph', '--method', 'control'))
        self.assertEqual(len(build_grid('crosstask')), 6 * 4 * 6)
        self.assertEqual(len(build_grid('transfer')), 6 * 3 * 12)
        self.assertEqual(len(build_grid('native')), 8)
        self.assertEqual(len(build_grid('large')), 16)
        self.assertTrue(all(c['matched_fpr'] for c in build_grid('matched')))


if __name__ == '__main__':
    unittest.main()

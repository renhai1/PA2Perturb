"""PA2Perturb, manuscript Sec. V and Appendix Algorithm 1."""

import logging
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, Flickr
from torch_geometric.utils import degree, to_undirected

from cis import (CISGenerator, OuterConvergence, Regions, StreamingMoments, alignment_loss,
                 full_alignment, normalized_attributes)
from mixed_data import load_mixed
from node_models import (NodeService, build_gnn, device_for, evaluate_nodes,
                         fit_surrogate, make_queries, query_predictions, role_config,
                         train_node_model, train_surrogate)
from prompt_graph.MyPrompt import DualPrompt
from protocol_config import HETERO, MAIN_DATASETS, WEBKB, add_arguments
from sampling import BATCH_SIZE, Neighborhood, SAMPLED
from verification import (REJECTED, classify_verdict, compute_mmd, permutation_test, seed_all,
                          timestamp, verify_outputs)


__all__ = ['add_arguments', 'load_data', 'run_pipeline', 'build_perturbation',
           'build_gnn', 'train_surrogate', 'train_node_model', 'verify_ownership', 'verify_black_box',
           'classify_verdict', 'compute_mmd', 'permutation_test', 'CISGenerator',
           'build_stable_regions', 'train_legal_reference']


def _one_split_mask(data):
    """Reduce multi-split masks (heterophilous datasets) to the first split."""
    for name in ('train_mask', 'val_mask', 'test_mask'):
        m = getattr(data, name, None)
        if m is not None and m.dim() > 1:
            setattr(data, name, m[:, 0])
    return data


def load_data(cfg, device):
    transform = T.Compose([T.NormalizeFeatures()])
    if cfg.dataset in ('Cora-P', 'Cora-F'):
        data, num_classes = load_mixed(cfg.dataset, transform, device)
    elif cfg.dataset in ('Cora', 'Citeseer', 'PubMed'):
        dataset = Planetoid(root='./data/Planetoid', name=cfg.dataset,
                            transform=transform)
        data = dataset[0].to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset == 'Flickr':
        dataset = Flickr(root='./data/Flickr/', transform=transform)
        data = dataset[0].to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset in HETERO:
        from torch_geometric.datasets import HeterophilousGraphDataset
        hetero_name = {'RomanEmpire': 'Roman-empire',
                       'AmazonRatings': 'Amazon-ratings'}.get(cfg.dataset, cfg.dataset)
        dataset = HeterophilousGraphDataset(root='./data/Hetero', name=hetero_name,
                                            transform=transform)
        data = _one_split_mask(dataset[0]).to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset == 'Actor':
        from torch_geometric.datasets import Actor
        dataset = Actor(root='./data/Actor', transform=transform)
        data = _one_split_mask(dataset[0]).to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset in WEBKB:
        from torch_geometric.datasets import WebKB
        dataset = WebKB(root='./data/WebKB', name=cfg.dataset, transform=transform)
        data = _one_split_mask(dataset[0]).to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset == 'Reddit':
        # Table II reports 11,606,919 undirected edges (23,213,838 orientations).
        # Use an independent cache so the dense PyG Reddit graph cannot be picked up.
        from torch_geometric.datasets import Reddit2
        dataset = Reddit2(root='./data/Reddit2', transform=transform)
        data = dataset[0].to(device)
        num_classes = dataset.num_classes
    elif cfg.dataset in ('ogbn-arxiv', 'ogbn-products'):
        from ogb.nodeproppred import PygNodePropPredDataset
        dataset = PygNodePropPredDataset(name=cfg.dataset, root='./data/ogb')
        data = dataset[0]
        data.y = data.y.reshape(-1)
        if cfg.dataset == 'ogbn-arxiv':
            # Section III-A uses the undirected graph in every training population.
            data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        split = dataset.get_idx_split()
        n = data.num_nodes
        for name, idx in (('train_mask', split['train']),
                          ('val_mask', split['valid']),
                          ('test_mask', split['test'])):
            m = torch.zeros(n, dtype=torch.bool)
            m[idx] = True
            setattr(data, name, m)
        data = data.to(device)
        num_classes = dataset.num_classes
    else:
        raise ValueError(f'unknown dataset {cfg.dataset}')
    feature_dim = data.x.size(1)

    if cfg.split == 'random' or (cfg.split == 'paper' and cfg.dataset in MAIN_DATASETS):
        n = data.num_nodes
        generator = torch.Generator(device=device).manual_seed(cfg.seed)
        perm = torch.randperm(n, generator=generator, device=device)
        n_tr, n_va = int(0.6 * n), int(0.8 * n)
        data.train_mask = torch.zeros(n, dtype=torch.bool, device=device)
        data.val_mask = torch.zeros(n, dtype=torch.bool, device=device)
        data.train_mask[perm[:n_tr]] = True
        data.val_mask[perm[n_tr:n_va]] = True
        data.test_mask = ~(data.train_mask | data.val_mask)
    if getattr(data, 'train_mask', None) is None:
        raise ValueError(f'{cfg.dataset} has no public split. Use --split paper.')
    return data, num_classes, feature_dim


def select_hard_nodes(logits, unlabeled, budget):
    """Entropy top-k within predicted classes. Redistribute exhausted class quotas."""
    if not 0 < budget <= int(unlabeled.sum()):
        raise ValueError('N_h must fit the unlabeled pool')
    logp = logits.log_softmax(1)
    entropy = -(logp.exp() * logp).sum(1)
    pseudo = logits.argmax(1)
    ranked = []
    for c in range(logits.size(1)):
        candidates = (unlabeled & (pseudo == c)).nonzero().flatten()
        k = min(budget, len(candidates))
        if k:
            ranked.append(candidates[entropy[candidates].topk(k).indices])
    # Ordering by within-class rank shares the budget across nonempty classes.
    ranks = torch.cat([torch.arange(len(ids), device=logits.device) for ids in ranked])
    selected = torch.cat(ranked)[ranks.argsort(stable=True)[:budget]]
    return selected, pseudo


def build_stable_regions(cfg, device, edge_index, embeddings, hard_nodes, num_nodes):
    """Keep the original topology and fix the filtered K-hop memberships once."""
    neighbors = Neighborhood(edge_index, num_nodes)
    deg = degree(edge_index[0], num_nodes=num_nodes)
    regions = {}
    for v in hard_nodes.tolist():
        subset = neighbors.neighborhood([v], cfg.K_hop)
        similarity = F.cosine_similarity(embeddings[v][None], embeddings[subset], dim=1)
        relative = (deg[subset] - deg[v]).abs() / deg[v].clamp_min(1)
        keep = (similarity >= cfg.tau_s) & (relative <= cfg.tau_d)
        # The center stays in its own region even for an isolated, zero-embedding node.
        region = subset[keep | (subset == v)]
        if cfg.region_mode == 'random':
            region = torch.randperm(num_nodes, device=device)[:len(region)]
        regions[v] = region
    return regions


def prepare_targets(cfg, device, source=None):
    """Train the clean surrogate, then hold both its parameters and predictions fixed."""
    seed_all(cfg.seed)
    data, classes, dim = load_data(cfg, device) if source is None else source
    train_idx = data.train_mask.nonzero().flatten()
    test_idx = data.test_mask.nonzero().flatten()
    start = timestamp(cfg)
    gnn, head, embeddings, logits = fit_surrogate(cfg, device, data, train_idx, dim, classes)
    timing = {'surrogate': timestamp(cfg) - start}
    start = timestamp(cfg)
    hard, pseudo = select_hard_nodes(logits, ~data.train_mask, cfg.total_select)
    hard_mask = torch.zeros_like(data.train_mask)
    hard_mask[hard] = True
    timing['region'] = timestamp(cfg) - start
    return SimpleNamespace(
        data=data, num_classes=classes, feature_dim=dim, num_orig=data.num_nodes,
        train_idx=train_idx, test_idx=test_idx, unlabeled_mask=~data.train_mask,
        surrogate_gnn=gnn, surrogate_cls=head, embeddings=embeddings, logits_all=logits,
        hard_nodes=hard, hard_mask=hard_mask, soft_mask=~hard_mask, pseudo_labels=pseudo,
        timing=timing)


def initial_prompt(cfg, x, hard_mask, mode=None):
    prompt = DualPrompt(x.size(1), mode=mode or cfg.prompt_mode).to(x.device)
    prompt.num_original = len(x)
    if cfg.prompt_init == 'mean':
        prompt.init_from_data(x, ~hard_mask, hard_mask)
    return prompt


def _sample_input(prompt, x, batch, P):
    ids = batch.nodes
    original = ids < P.num_orig
    hard = torch.zeros_like(original)
    hard[original] = P.hard_mask[ids[original]]
    if hasattr(prompt, 'graph_input'):
        return prompt.graph_input(x[ids], batch.edges, hard, P.num_orig, 1.0,
                                  original_mask=original)
    return prompt(x[ids], hard, original_mask=original), batch.edges


def prompt_loss(labels, truth, hard, pseudo, beta):
    """Eq. (16) sums each set separately, even when their sizes differ."""
    return (F.cross_entropy(labels, truth, reduction='sum')
            + beta * F.cross_entropy(hard, pseudo, reduction='sum'))


def _prompt_step(cfg, P, prompt, optimizer, x, edges, sampler=None, rng=None, stream=None):
    """Eq. (16) never uses true labels from validation or test nodes."""
    optimizer.zero_grad()
    if sampler is None:
        if hasattr(prompt, 'graph_input'):
            inputs, edges = prompt.graph_input(x, edges, P.hard_mask, P.num_orig, 1.0)
        else:
            inputs = prompt(x, P.hard_mask)
        logits = P.surrogate_cls(P.surrogate_gnn(inputs, edges))[0]
        labels, hard = logits[P.train_idx], logits[P.hard_nodes]
        train_ids = P.train_idx
    else:
        train_ids = P.train_idx[torch.randperm(len(P.train_idx), device=x.device)[:BATCH_SIZE]]

        def sampled_logits(roots):
            batch = sampler.sample(roots, rng)
            inputs, local_edges = _sample_input(prompt, x, batch, P)
            h = P.surrogate_gnn(inputs, local_edges)[:batch.size]
            if stream is not None:
                stream.update(h.detach())
            return P.surrogate_cls(h)[0]

        labels = sampled_logits(train_ids)
        hard = sampled_logits(P.hard_nodes)
    loss = prompt_loss(labels, P.data.y[train_ids], hard, P.pseudo_labels[P.hard_nodes], cfg.beta)
    loss.backward()
    optimizer.step()
    return loss.detach()


def fit_fixed_prompt(cfg, P, prompt):
    """Appendix Algorithm 2 and controlled GPL comparisons on a fixed graph."""
    graph = P.perturbed_data
    sampler = Neighborhood(graph.edge_index, graph.num_nodes) if cfg.dataset in SAMPLED else None
    rng = np.random.default_rng(cfg.seed)
    optimizer = torch.optim.Adam(prompt.parameters(), lr=cfg.prompt_lr)
    steps = getattr(P, 'outer_steps', cfg.outer_epochs) * cfg.n_inner
    for _ in range(steps):
        _prompt_step(cfg, P, prompt, optimizer, graph.x, graph.edge_index, sampler, rng)
    return prompt.eval().requires_grad_(False)


def _sampled_alignment(cfg, P, regions, sampler, rng, stream, x):
    # Cover all CIS nodes and the union of their regions in one differentiable pass.
    roots = torch.unique(torch.cat((regions.cis, regions.nodes)))
    batch = sampler.sample(roots, rng, keep_edges=regions.edges)
    inputs, local_edges = _sample_input(P.prompt, x, batch, P)
    h = P.surrogate_gnn(inputs, local_edges)
    inverse = torch.empty(len(x), dtype=torch.long, device=x.device)
    inverse[batch.nodes] = torch.arange(len(batch.nodes), device=x.device)
    # As in the inner step, only roots have a full two-layer receptive field.
    original_roots = roots[roots < P.num_orig]
    stream.update(h[inverse[original_roots]].detach())
    centroids = regions.centroids(h, inverse[regions.nodes])
    return alignment_loss(h[inverse[regions.cis]], stream.get(), centroids, cfg.gamma)


def released_graph(data, edges, cis_features):
    """Only the original nodes have labels and split membership. Prompts stay private."""
    n = len(cis_features)
    labels = torch.cat((data.y, data.y.new_full((n,), -1)))
    graph = Data(x=torch.cat((data.x, cis_features.detach())), edge_index=edges, y=labels,
                 num_original=data.num_nodes)
    for name in ('train_mask', 'val_mask', 'test_mask'):
        setattr(graph, name, F.pad(getattr(data, name), (0, n), value=False))
    return graph


def optimize_cis(cfg, P, regions):
    """First-order alternating optimization. A single batched generator call per round."""
    x = P.data.x
    edges = torch.cat((P.data.edge_index, regions.edges), dim=1)
    P.prompt = initial_prompt(cfg, x, P.hard_mask)
    P.cis_gen = CISGenerator(P.feature_dim, regions.size, cfg.hidden,
                             normalize=normalized_attributes(x)).to(x.device)
    P.region_mean_feats = regions.means(x)
    opt_c = torch.optim.Adam(P.cis_gen.parameters(), lr=cfg.cis_lr)
    opt_p = torch.optim.Adam(P.prompt.parameters(), lr=cfg.prompt_lr)
    rng = np.random.default_rng(cfg.seed)
    sampler = stream = None
    if cfg.dataset in SAMPLED:
        sampler = Neighborhood(edges, len(x) + len(regions.cis))
        stream = StreamingMoments(momentum=0.9 if cfg.dataset == 'Reddit' else None)
    convergence = OuterConvergence(cfg)
    P.outer_steps = 0
    for epoch in range(cfg.outer_epochs):
        P.outer_steps = epoch + 1
        cis_x = P.cis_gen(P.region_mean_feats)
        inner = torch.cat((x, cis_x.detach()))
        for _ in range(cfg.n_inner):
            _prompt_step(cfg, P, P.prompt, opt_p, inner, edges, sampler, rng, stream)
        if cfg.constraints == 'off':
            # -E removes both terms of L_c. There is no remaining generator objective.
            continue
        P.prompt.requires_grad_(False)
        opt_c.zero_grad()
        injected = torch.cat((x, cis_x))
        if sampler is None:
            h = P.surrogate_gnn(P.prompt(injected, P.hard_mask), edges)
            loss = full_alignment(h, regions, cfg.gamma)
        else:
            loss = _sampled_alignment(cfg, P, regions, sampler, rng, stream, injected)
        loss.backward()
        opt_c.step()
        P.prompt.requires_grad_(True)
        if convergence.update(loss):
            logging.info('CIS loss converged at iteration %s', epoch + 1)
            break
    P.prompt.eval().requires_grad_(False)
    P.cis_gen.eval().requires_grad_(False)
    with torch.no_grad():
        P.perturbed_data = released_graph(P.data, edges, P.cis_gen(P.region_mean_feats))
    P.cis_indices = regions.cis
    P.total_cis_nodes = len(regions.cis)
    P.hard_mask_full = F.pad(P.hard_mask, (0, P.total_cis_nodes), value=False)
    P.perturbed_edge_index = edges
    P.legal_train_idx = P.train_idx


def build_perturbation(cfg, device, source=None):
    """Single implementation shared by the CLI, controls, transfer and task adapters."""
    P = prepare_targets(cfg, device, source)
    start = timestamp(cfg)
    P.stable_regions = build_stable_regions(cfg, device, P.data.edge_index, P.embeddings,
                                            P.hard_nodes, P.num_orig)
    P.timing['region'] += timestamp(cfg) - start
    start = timestamp(cfg)
    regions = Regions(P.stable_regions.values(), P.num_orig, cfg.trigger_size)
    optimize_cis(cfg, P, regions)
    P.timing['bilevel'] = timestamp(cfg) - start
    return P


def train_legal_reference(cfg, device, P):
    return train_node_model(role_config(cfg, 'legal'), device, P.feature_dim, P.num_classes,
                            P.perturbed_data.x, P.perturbed_data.edge_index,
                            P.perturbed_data.y, P.train_idx)


def verify_black_box(cfg, P, reference, service, *, threshold=None, output='probabilities'):
    """Audit one service using only its returned class probabilities, logits or labels.

    Both callables receive (features, edge_index, target_ids). The owner's reference
    returns probabilities. Supply the frozen threshold from offline calibration.
    """
    queries = make_queries(cfg, P.perturbed_data, P.hard_nodes, P.prompt, P.hard_mask, P.num_orig)
    legal = query_predictions(reference, queries).cpu()
    suspect = query_predictions(service, queries, output).cpu()
    valid = torch.isfinite(suspect.reshape(len(suspect), -1)).all(1) & torch.isfinite(legal).all(1)
    if not valid.any():
        return {'verdict': REJECTED, 'agreement': None, 'p': None, 'mmd': None, 'available': 0}
    if output == 'labels':
        cfg = Namespace(**{**vars(cfg), 'criterion': 'label'})
    result = verify_outputs(legal[valid], suspect[valid], cfg, threshold)
    return dict(result, available=int(valid.sum()), query_graphs=len(queries))


def verify_ownership(legal_gnn, legal_cls, suspect_gnn, suspect_cls, query_data,
                     prompt_module, hard_nodes, hard_mask_q, cfg, label='Suspect', *,
                     num_orig=None, threshold=None):
    """Single local audit with a previously calibrated threshold."""
    if num_orig is None:
        num_orig = getattr(query_data, 'num_original', None)
    if num_orig is None:
        num_orig = len(hard_mask_q)
    P = SimpleNamespace(perturbed_data=query_data, hard_nodes=hard_nodes, prompt=prompt_module,
                        hard_mask=hard_mask_q, num_orig=num_orig)
    reference = NodeService(legal_gnn.eval(), legal_cls.eval(), query_data)
    service = NodeService(suspect_gnn.eval(), suspect_cls.eval(), query_data)
    result = verify_black_box(cfg, P, reference, service, threshold=threshold)
    logging.info('[%s] %s', label, result)
    return result


def evaluate_protection(cfg, P, *, extra_graphs=None):
    start = timestamp(cfg)
    queries = make_queries(cfg, P.perturbed_data, P.hard_nodes, P.prompt, P.hard_mask, P.num_orig)
    query_time = timestamp(cfg) - start
    result = evaluate_nodes(cfg, P.data.x.device, P.data, P.perturbed_data, P.num_classes,
                            P.train_idx, P.test_idx, lambda model: query_predictions(model, queries),
                            extra_graphs=extra_graphs)
    result.update(outer_steps=getattr(P, 'outer_steps', 0),
                  n_cis_nodes=P.perturbed_data.num_nodes - P.num_orig,
                  n_cis_edges=P.perturbed_data.edge_index.size(1) - P.data.edge_index.size(1),
                  queries_per_audit=len(queries),
                  surr_acc=(P.pseudo_labels[P.test_idx] == P.data.y[P.test_idx]).float().mean().item())
    result['timing'].update(P.timing, query_build=query_time)
    result['timing']['verification'] += query_time
    return result


def run_pipeline(cfg):
    start = timestamp(cfg)
    requested = vars(cfg).copy()
    if cfg.tune_ablation:
        from experiments.tune import select_weights
        score, beta, gamma = select_weights(cfg)
        cfg = Namespace(**{**requested, 'beta': beta, 'gamma': gamma, 'tune_ablation': False})
    P = build_perturbation(cfg, device_for(cfg))
    result = evaluate_protection(cfg, P)
    if requested['tune_ablation']:
        result['selection'] = {'validation_accuracy': score, 'beta': beta, 'gamma': gamma}
        result['config'] = requested
    result['timing']['total'] = timestamp(cfg) - start
    logging.info('VSR %.4f | FPR %.4f | CAR %.4f | threshold %s',
                 result['vsr'], result['fpr'], result['car'], result['threshold'])
    return result

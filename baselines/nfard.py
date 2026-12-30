"""NFARD. Compare log-probability fingerprints on high-entropy boundary nodes."""

import numpy as np
import torch

from baselines import common
from node_models import device_for, fit_service, make_queries, query_predictions, role_config
from pipeline import prepare_targets

N_REF = 5


def _similarity(a, b):
    a = np.log(a.clip(min=1e-12)).ravel()
    b = np.log(b.clip(min=1e-12)).ravel()
    return np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)


def run(cfg):
    device = device_for(cfg)
    P = prepare_targets(cfg, device)
    queries = make_queries(cfg, P.data, P.hard_nodes, None, None, P.num_orig)
    local = role_config(cfg, 'legal')
    source = fit_service(local, device, P.data, P.train_idx, P.num_classes)
    signature = query_predictions(source, queries).cpu().numpy()
    refs = []
    for _ in range(N_REF):
        idx = P.train_idx[torch.randperm(len(P.train_idx), device=device)[:len(P.train_idx) // 2]]
        model = fit_service(local, device, P.data, idx, P.num_classes)
        refs.append(_similarity(signature, query_predictions(model, queries).cpu().numpy()))
    lower, upper = np.quantile(refs, [0.25, 0.75])

    def similarity(legal, suspect, idx):
        return _similarity(signature[idx], suspect[idx])

    # The IQR reference models are separate from the held-out clean population.
    return common.score_result(cfg, P.data, P.num_classes, P.data, P.data, P.hard_nodes,
                               similarity, float(upper + 1.5 * (upper - lower)))

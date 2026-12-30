"""DPGBA (KDD 2024): distribution-preserving graph backdoor attack.

Core mechanism reimplemented (official: github.com/zzwjames/DPGBA, built on
UGBA): UGBA framework plus (1) an OOD discriminator trained adversarially so
trigger embeddings look in-distribution (L_D), (2) a memory loss making
trigger embeddings mutually similar and close to the target-class centroid
(L_E), (3) a difficulty-weighted target loss exp(-p_t) (L_T).
"""

from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline import train_surrogate, train_node_model
from baselines import common, ugba


N_REF_REAL = 600  # subsample real nodes for the discriminator (memory)
ROUNDS = 10
INNER_EPOCHS = 10


def prepare(cfg):
    device, data, num_classes, feature_dim, train_idx, test_idx = common.setup(cfg)
    _, _, logits_all, _, _ = train_surrogate(
        cfg, device, data, train_idx, test_idx, feature_dim, num_classes)
    targets = ugba.select_targets(logits_all, data, train_idx, common.budget(cfg),
                                  device)
    internal = common.er_trigger_edges(ugba.TRIGGER_SIZE, 0.5, device)
    gen = ugba.TriggerGen(feature_dim, ugba.TRIGGER_SIZE).to(device)
    disc = nn.Sequential(nn.Linear(cfg.hidden, 64), nn.ReLU(),
                         nn.Linear(64, 1)).to(device)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    inner_cfg = Namespace(**{**vars(cfg), 'epochs': INNER_EPOCHS})
    t_label = common.TARGET_CLASS

    for r in range(ROUNDS):
        with torch.no_grad():
            trig_x = ugba.match_norm(gen(data.x[targets]), data.x[targets])
        poisoned, trig_nodes = common.inject_trigger(
            data, targets, trig_x.view(len(targets), ugba.TRIGGER_SIZE, -1), internal, t_label)
        victim_gnn, victim_cls = train_node_model(
            inner_cfg, device, feature_dim, num_classes, poisoned.x,
            poisoned.edge_index, poisoned.y,
            train_idx)

        def extra(trig_x, poisoned, logits, victim_gnn, trig_nodes):
            h_all = victim_gnn(poisoned.x, poisoned.edge_index)
            h_trig = h_all[trig_nodes]
            real_idx = torch.randperm(data.num_nodes, device=device)[:N_REF_REAL]
            h_real = h_all[real_idx]
            # discriminator step on detached embeddings
            opt_d.zero_grad()
            ld = bce(disc(h_trig.detach()), torch.zeros(len(h_trig), 1, device=device)) \
               + bce(disc(h_real.detach()), torch.ones(len(h_real), 1, device=device))
            ld.backward()
            opt_d.step()
            # generator fooling loss
            l_D = bce(disc(h_trig), torch.ones(len(h_trig), 1, device=device))
            # memory loss: mutual similarity + target-class centroid
            hn = F.normalize(h_trig, dim=1)
            sim = hn @ hn.t()
            off = sim[~torch.eye(len(hn), dtype=torch.bool, device=device)]
            centroid = h_all[train_idx[data.y[train_idx] == t_label]].mean(0)
            l_E = (1 - off.mean()) + (1 - F.cosine_similarity(
                h_trig, centroid.unsqueeze(0), dim=1)).mean()
            # difficulty-weighted target loss
            p_t = F.softmax(logits[targets], dim=1)[:, t_label]
            ce = F.cross_entropy(logits[targets],
                                 torch.full((len(targets),), t_label,
                                            dtype=torch.long, device=device),
                                 reduction='none')
            l_T = (torch.exp(-p_t) * ce).mean()
            return cfg.gamma * (l_D + l_E) + l_T

        gen = ugba.optimize_trigger(cfg, device, data, targets, victim_gnn,
                                    victim_cls, gen, internal, extra)

    with torch.no_grad():
        trig_x = ugba.match_norm(gen(data.x[targets]), data.x[targets])
    poisoned, _ = common.inject_trigger(
        data, targets, trig_x.view(len(targets), ugba.TRIGGER_SIZE, -1), internal, t_label)
    queries = common.random_targets(test_idx, cfg.total_select, device)
    with torch.no_grad():
        query_x = ugba.match_norm(gen(data.x[queries]), data.x[queries])
    query_data, _ = common.inject_trigger(
        data, queries, query_x.view(len(queries), ugba.TRIGGER_SIZE, -1), internal,
        t_label, relabel=False)
    return common.TriggerGraphs(data, num_classes, poisoned, targets, query_data, queries)


def run(cfg):
    return prepare(cfg).evaluate(cfg)

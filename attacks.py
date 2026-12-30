"""Training-side defenses from the appendix, Adversarial Attack Settings."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data


def prune(data, ratio=0.1):
    """Rank endpoint feature cosine similarities. Remove both directions together."""
    if not 0 <= ratio <= 1:
        raise ValueError('The pruning ratio must lie in [0, 1]')
    if not ratio:
        return data
    u, v = data.edge_index
    keys = torch.minimum(u, v) * data.num_nodes + torch.maximum(u, v)
    pairs, inverse = keys.unique(return_inverse=True)
    count = int(len(pairs) * ratio)
    if count == 0:
        return data
    scores = []
    for chunk in pairs.split(8192):
        a, b = chunk // data.num_nodes, chunk % data.num_nodes
        scores.append(F.cosine_similarity(data.x[a], data.x[b], dim=1))
    drop = torch.zeros_like(pairs, dtype=torch.bool)
    drop[torch.cat(scores).argsort(stable=True)[:count]] = True
    return Data(x=data.x, y=data.y, edge_index=data.edge_index[:, ~drop[inverse]])


def _descriptors(x, edges):
    """Reconstruct attributes, the neighborhood feature mean and log degree."""
    n = len(x)
    adjacency = torch.sparse_coo_tensor(edges.flip(0), x.new_ones(edges.size(1)), (n, n))
    degree = torch.bincount(edges[1], minlength=n).to(x.dtype)[:, None]
    mean = torch.sparse.mm(adjacency, x) / degree.clamp_min(1)
    return torch.cat((x, mean, degree.log1p()), dim=1)


class OutlierDetector:
    """Fit once before training, reuse the fitted reconstructor and cutoff at query time."""

    def __init__(self, data, epochs):
        features = _descriptors(data.x, data.edge_index)
        width = features.size(1)
        hidden = min(128, max(1, width // 3))
        self.model = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(),
                                   nn.Linear(hidden, width)).to(data.x.device)
        self.mean = features.mean(0)
        self.std = features.std(0, unbiased=False).clamp_min(1e-6)
        values = (features - self.mean) / self.std
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        for _ in range(epochs):
            for idx in torch.randperm(len(values), device=values.device).split(1024):
                opt.zero_grad()
                F.mse_loss(self.model(values[idx]), values[idx]).backward()
                opt.step()
        self.model.eval().requires_grad_(False)
        self.threshold = torch.quantile(self._error(values), 0.97)

    @torch.no_grad()
    def _error(self, values):
        return torch.cat([(self.model(x) - x).square().mean(1) for x in values.split(1024)])

    @torch.no_grad()
    def errors(self, x, edges):
        values = (_descriptors(x, edges) - self.mean) / self.std
        return self._error(values)

    @torch.no_grad()
    def filter(self, x, edges, y=None):
        keep = self.errors(x, edges) <= self.threshold
        mapping = torch.full((len(x),), -1, device=x.device, dtype=torch.long)
        mapping[keep] = torch.arange(int(keep.sum()), device=x.device)
        edge_mask = keep[edges[0]] & keep[edges[1]]
        graph = Data(x=x[keep], edge_index=mapping[edges[:, edge_mask]],
                     y=y[keep] if y is not None else None)
        return graph, mapping


@dataclass
class Detection:
    suspicious: torch.Tensor
    target: int

    def loss(self, logits, labels, indices):
        """Suppress the inferred target on detections, use CE on other labeled nodes."""
        flagged = self.suspicious[indices]
        loss = logits.new_zeros(())
        if (~flagged).any():
            loss = F.cross_entropy(logits[~flagged], labels[~flagged])
        if flagged.any():
            # -log(1 - p_target) in logit space, stable for very confident predictions.
            bad = logits[flagged]
            other = torch.arange(bad.size(1), device=bad.device) != self.target
            loss = loss + (bad.logsumexp(1) - bad[:, other].logsumexp(1)).mean()
        return loss


def detection_cutoff(scores, y, train_idx):
    """The first consecutive pair of non-target labels determines the score cutoff."""
    order = scores.argsort(descending=True, stable=True)
    ranked = train_idx[order]
    target = int(y[ranked[0]])
    other = y[ranked] != target
    pairs = (other[:-1] & other[1:]).nonzero().flatten()
    flags = torch.zeros_like(y, dtype=torch.bool)
    if len(pairs):
        cutoff = scores[order[pairs[0]]]
        flags[train_idx] = scores > cutoff
    return Detection(flags, target)


@torch.no_grad()
def rigbd(data, train_idx, predict_logits, trials, drop_ratio):
    """Sum prediction KL divergences under repeated random edge removals."""
    if trials < 1 or not 0 < drop_ratio < 1:
        raise ValueError('RIGBD requires trials >= 1 and a drop ratio in (0, 1)')
    u, v = data.edge_index
    keys = torch.minimum(u, v) * data.num_nodes + torch.maximum(u, v)
    pairs, inverse = keys.unique(return_inverse=True)
    base = predict_logits(data.edge_index).log_softmax(1)
    scores = base.new_zeros(len(train_idx))
    for _ in range(trials):
        keep = torch.rand(len(pairs), device=u.device) >= drop_ratio
        logits = predict_logits(data.edge_index[:, keep[inverse]])
        scores += F.kl_div(logits.log_softmax(1), base, reduction='none',
                           log_target=True).sum(1)
    return detection_cutoff(scores, data.y, train_idx)

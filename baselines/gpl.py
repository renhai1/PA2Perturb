"""Controlled GPL adaptations on the same frozen protected graph (Table IV)."""

import time

import torch
from torch import nn
import torch.nn.functional as F

from node_models import device_for
from pipeline import build_perturbation, evaluate_protection, fit_fixed_prompt


class _GPF(nn.Module):
    """GPF core: additive global feature prompt (x + emb)."""
    def __init__(self, dim):
        super().__init__()
        self.global_emb = nn.Parameter(torch.empty(1, dim))
        nn.init.xavier_uniform_(self.global_emb)


class _GPFPlus(nn.Module):
    """GPF+ core: softmax-weighted prompt bank."""
    def __init__(self, dim, p_num):
        super().__init__()
        self.p_list = nn.Parameter(torch.empty(p_num, dim))
        self.a = nn.Linear(dim, p_num)
        nn.init.xavier_uniform_(self.p_list)


class _Gprompt(nn.Module):
    """GraphPrompt core: element-wise token scaling."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, dim))
        nn.init.xavier_uniform_(self.weight)


class _GSPF(nn.Module):
    """GSPF (arXiv 2406.10498): selective prompt feature.

    Node prompt = attention over k basis vectors; selective gate r=sigma(MLP(x))
    suppresses noisy nodes: x_hat = x + zeta * r * p_hat.
    """
    def __init__(self, dim, k=5):
        super().__init__()
        self.basis = nn.Parameter(torch.randn(k, dim) * 0.01)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def modulate(self, x, zeta):
        attn = F.softmax(x @ self.basis.t(), dim=1)
        p_hat = attn @ self.basis
        r = self.gate(x)
        return x + zeta * r * p_hat


class _LRGMP(nn.Module):
    """LR-GMP (arXiv 2604.11257): low-rank graph message prompt M~=M+U V^T (Eq.18).

    Inductive instance-specific factor U=phi(M;W) (Eq.19). Simplified to an
    input-level low-rank feature adapter H~=H+(H W) V^T on the node-feature
    channel (the pipeline encoder uses no edge features/weights, so the unified
    message prompt is instantiated on node features only).
    """
    def __init__(self, dim, rank=8):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.V = nn.Parameter(torch.randn(dim, rank) * 0.01)

    def modulate(self, x, zeta):
        u = x @ self.W                       # instance-specific factor (Eq.19)
        return x + zeta * (u @ self.V.t())   # low-rank additive prompt (Eq.18)


class GPLPrompt(nn.Module):
    """Input-feature or prompt-graph adapter. CIS feature rows are held fixed."""

    def __init__(self, kind, dim, p_num=5):
        super().__init__()
        self.kind = kind
        if kind == 'gpf':
            self.gpf = _GPF(dim)
        elif kind == 'gpf-plus':
            self.gpf = _GPFPlus(dim, p_num)
        elif kind == 'gprompt':
            self.gp = _Gprompt(dim)
        elif kind == 'gspf':
            self.gspf = _GSPF(dim, p_num)
        elif kind == 'gmp':
            self.lrgmp = _LRGMP(dim, rank=8)
        elif kind in ('prog', 'allinone'):
            self.tokens = nn.Parameter(torch.randn(p_num, dim) * 0.01)
        elif kind == 'uniprompt':
            self.edge_weight = nn.Parameter(torch.ones(p_num))
            self.neighbors = None
        else:
            # legacy / gppt / multigprompt / supt: learnable token bank
            self.tokens = nn.Parameter(torch.randn(p_num, dim) * 0.01)
            self.attn = nn.Linear(dim, p_num)

    @torch.no_grad()
    def _knn(self, x):
        k = min(len(self.edge_weight), len(x) - 1)
        if k < 1:
            return None
        normalized = F.normalize(x, dim=1)
        neighbors = []
        for start in range(0, len(x), 256):
            scores = normalized[start:start + 256] @ normalized.T
            row = torch.arange(len(scores), device=x.device)
            scores[row, start + row] = -torch.inf
            neighbors.append(scores.topk(k, dim=1).indices)
        return torch.cat(neighbors)

    def graph_input(self, x, edges, hard_mask, num_orig, zeta, *, original_mask=None):
        full = original_mask is None
        if full:
            original_mask = torch.arange(len(x), device=x.device) < num_orig
        nodes = original_mask.nonzero().flatten()
        features = x[nodes]
        if self.kind in ('prog', 'allinone'):
            # A learnable virtual prompt clique, connected only to original nodes.
            tokens = self.tokens * zeta
            partner = (F.normalize(features, dim=1) @ F.normalize(tokens, dim=1).T).argmax(1)
            attach = torch.stack((nodes, partner + len(x)))
            internal = torch.triu_indices(len(tokens), len(tokens), offset=1, device=x.device)
            extra = torch.cat((internal + len(x), attach), 1)
            return torch.cat((x, tokens)), torch.cat((edges, extra, extra.flip(0)), 1)
        if self.kind == 'uniprompt':
            # Learn a weight for every neighbor rank of the kNN prompt graph.
            if full and self.neighbors is None:
                self.neighbors = self._knn(features)
            ids = self.neighbors if full else self._knn(features)
            if ids is None:
                return x, edges
            weights = self.edge_weight[:ids.size(1)].softmax(0)
            message = sum(w * features[index] for w, index in zip(weights, ids.T))
            modulated = features + zeta * message
        elif self.kind == 'gpf':
            modulated = features + zeta * self.gpf.global_emb
        elif self.kind == 'gpf-plus':
            weights = self.gpf.a(features).softmax(1)
            modulated = features + zeta * (weights @ self.gpf.p_list)
        elif self.kind == 'gprompt':
            modulated = features * (zeta * self.gp.weight)
        elif self.kind == 'gspf':
            modulated = self.gspf.modulate(features, zeta)
        elif self.kind == 'gmp':
            modulated = self.lrgmp.modulate(features, zeta)
        else:
            modulated = features + zeta * (self.attn(features).softmax(1) @ self.tokens)
        return x.index_copy(0, nodes, modulated), edges


def run(cfg, kind):
    start = time.perf_counter()
    device = device_for(cfg)
    P = build_perturbation(cfg, device)
    prompt = GPLPrompt(kind, P.feature_dim).to(device)
    P.prompt = fit_fixed_prompt(cfg, P, prompt)
    result = evaluate_protection(cfg, P)
    result['timing']['total'] = time.perf_counter() - start
    return result

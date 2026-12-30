"""CIS generation, fixed region connectivity and alignment (Eqs. 9–13)."""

import torch
from torch import nn
import torch.nn.functional as F


class OuterConvergence:
    """Stop only the alternating loop after consecutive small relative changes."""

    def __init__(self, cfg):
        self.tolerance = cfg.convergence_tol
        self.patience = cfg.convergence_patience
        if self.tolerance < 0 or self.patience < 1:
            raise ValueError('Expected nonnegative tolerance and positive patience')
        self.previous = None
        self.stable = self.steps = 0

    def update(self, loss):
        self.steps += 1
        if not self.tolerance:
            return False
        current = float(loss.detach())
        if self.previous is None:
            self.previous = current
            return False
        limit = self.tolerance * max(abs(self.previous), 1e-12)
        self.stable = self.stable + 1 if abs(current - self.previous) <= limit else 0
        self.previous = current
        return self.stable >= self.patience


class CISGenerator(nn.Module):
    def __init__(self, input_dim, trigger_size, hidden_dim=256, *, normalize=False):
        super().__init__()
        if trigger_size < 1:
            raise ValueError('A CIS requires at least one node')
        self.trigger_size = trigger_size
        self.input_dim = input_dim
        self.normalize = normalize
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, trigger_size * input_dim))

    def forward(self, region_feats):
        x = self.mlp(region_feats).reshape(-1, self.input_dim)
        return F.normalize(F.relu(x), p=1, dim=1) if self.normalize else x


def normalized_attributes(x):
    """Allow empty rows in a nonnegative, row-normalized input domain."""
    if x.min() < 0:
        return False
    norms = x.sum(1)
    return bool(((norms == 0) | torch.isclose(norms, torch.ones_like(norms))).all())


class Regions:
    """An ordered list of original node sets, one per target. Overlaps are allowed."""

    def __init__(self, groups, num_orig, size):
        if size < 1:
            raise ValueError('A CIS requires at least one node')
        self.groups = list(groups)
        self.num_orig = num_orig
        self.size = size
        if not self.groups or any(not len(g) for g in self.groups):
            raise ValueError('Expected nonempty regions')
        device = self.groups[0].device
        self.nodes = torch.cat(self.groups)
        self.counts = torch.tensor([len(g) for g in self.groups], device=device)
        ids = torch.arange(len(self.groups), device=device)
        self.membership = ids.repeat_interleave(self.counts)
        self.cis = torch.arange(num_orig, num_orig + len(ids) * size, device=device)
        blocks = self.cis.view(-1, size)
        attach = torch.stack((blocks[self.membership].flatten(),
                              self.nodes.repeat_interleave(size)))
        a, b = torch.triu_indices(size, size, offset=1, device=device)
        internal = torch.stack((blocks[:, a].flatten(), blocks[:, b].flatten()))
        forward = torch.cat((internal, attach), dim=1)
        self.edges = torch.cat((forward, forward.flip(0)), dim=1)

    def means(self, x, nodes=None):
        values = x[self.nodes if nodes is None else nodes]
        sums = values.new_zeros((len(self.groups), x.size(1)))
        return sums.index_add_(0, self.membership, values) / self.counts[:, None]

    def centroids(self, embeddings, nodes=None):
        return self.means(embeddings, nodes).repeat_interleave(self.size, dim=0)


def moments(h):
    """Population covariance, with denominator |S| (including for a single node)."""
    mean = h.mean(0)
    centered = h - mean
    return mean, centered.T @ centered / len(h)


class StreamingMoments:
    """Sampled original-node statistics, updated without retaining earlier graphs."""

    def __init__(self, momentum=None):
        self.momentum = momentum
        self.count = 0

    @torch.no_grad()
    def update(self, h):
        if not len(h):
            return
        batch_mean, batch_cov = moments(h)
        if self.count == 0:
            self.mean, self.cov = batch_mean, batch_cov
        else:
            weight = (len(h) / (self.count + len(h)) if self.momentum is None
                      else 1.0 - self.momentum)
            delta = batch_mean - self.mean
            self.mean = self.mean.lerp(batch_mean, weight)
            self.cov = self.cov.lerp(batch_cov, weight)
            if self.momentum is None:
                # Pooled population covariance includes the between-batch correction.
                self.cov = self.cov + weight * (1 - weight) * torch.outer(delta, delta)
        self.count += len(h)

    def get(self):
        if not self.count:
            raise ValueError('No original-node embeddings have been accumulated')
        return self.mean, self.cov


class _MatrixRoot(torch.autograd.Function):
    """PSD square root with a Sylvester derivative, finite on a repeated spectrum."""

    @staticmethod
    def forward(ctx, matrix):
        eigenvalues, basis = torch.linalg.eigh((matrix + matrix.T) * 0.5)
        roots = eigenvalues.clamp_min(0).sqrt()
        ctx.save_for_backward(roots, basis)
        return (basis * roots) @ basis.T

    @staticmethod
    def backward(ctx, grad):
        roots, basis = ctx.saved_tensors
        denom = roots[:, None] + roots[None, :]
        projected = basis.T @ ((grad + grad.T) * 0.5) @ basis
        solution = torch.where(denom > 0, projected / denom.clamp_min(
            torch.finfo(denom.dtype).tiny), 0.0)
        return basis @ solution @ basis.T


def wasserstein_squared(h_cis, original):
    """Squared Gaussian W2. The small Gram form has the same nonzero spectrum."""
    mu_o, cov_o = original
    mu_c, cov_c = moments(h_cis)
    if len(h_cis) == 1:
        cross = h_cis.new_zeros(())
    elif len(h_cis) <= h_cis.size(1):
        # D D^T and D^T D share their positive eigenvalues for
        # D = centered_cis @ sqrt(cov_o) / sqrt(n_cis).
        centered = h_cis - mu_c
        gram = (centered @ cov_o @ centered.T) / len(h_cis)
        cross = _MatrixRoot.apply(gram).trace()
    else:
        root = _MatrixRoot.apply(cov_o)
        cross = _MatrixRoot.apply(root @ cov_c @ root).trace()
    return ((mu_c - mu_o).square().sum() + cov_c.trace() + cov_o.trace()
            - 2 * cross).clamp_min(0)


def alignment_loss(h_cis, original, centroids, gamma):
    dist = wasserstein_squared(h_cis, original)
    semantic = (1 - F.cosine_similarity(h_cis, centroids, dim=1)).sum()
    return dist + gamma * semantic


def full_alignment(embeddings, regions, gamma):
    """All three quantities depend on the same current prompt-modulated pass."""
    return alignment_loss(embeddings[regions.cis], moments(embeddings[:regions.num_orig]),
                          regions.centroids(embeddings), gamma)

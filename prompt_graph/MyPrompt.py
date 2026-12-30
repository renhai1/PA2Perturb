"""Input prompts for original graph nodes, Eqs. (14), (15) and (20)."""

import torch
from torch import nn


class DualPrompt(nn.Module):
    """One row for the unified ablation, two for the main method."""

    def __init__(self, feature_dim, mode='dual'):
        super().__init__()
        if mode not in ('dual', 'unified'):
            raise ValueError(mode)
        self.mode = mode
        self.num_original = None
        self.P = nn.Parameter(torch.ones(2 if mode == 'dual' else 1, feature_dim))

    @property
    def P_soft(self):
        return self.P[0]

    @property
    def P_hard(self):
        return self.P[-1]

    @torch.no_grad()
    def init_from_data(self, x, soft_mask, hard_mask):
        """Only original nodes contribute to the two group means."""
        self.num_original = len(x)
        if self.mode == 'unified':
            self.P_soft.copy_(x.mean(0))
        else:
            if not soft_mask.any() or not hard_mask.any():
                raise ValueError('The dual prompt requires nonempty soft and hard sets')
            self.P_soft.copy_(x[soft_mask].mean(0))
            self.P_hard.copy_(x[hard_mask].mean(0))
        return self

    def forward(self, x, hard_mask, zeta=1.0, *, original_mask=None):
        """A short mask covers an original prefix. Batches can interleave CIS."""
        if original_mask is None:
            n = self.num_original if self.num_original is not None else hard_mask.numel()
            if n > len(x) or n > len(hard_mask):
                raise ValueError('For sampled or batched inputs, supply an original_mask')
            scale = torch.where(hard_mask[:n, None], self.P_hard, self.P_soft)
            original = x[:n] * (zeta * scale)
            return original if n == len(x) else torch.cat((original, x[n:]))
        scale = torch.where(hard_mask[:, None], self.P_hard, self.P_soft)
        return torch.where(original_mask[:, None], x * (zeta * scale), x)


class MyPrompt(DualPrompt):
    """Backward-compatible alias."""

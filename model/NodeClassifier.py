"""Node classification head shared by all four encoders."""

import torch.nn as nn
import torch.nn.functional as F


class NodeClassifier(nn.Module):
    """Two linear layers with ReLU and dropout after the first layer."""

    def __init__(self, hid_dim: int, num_classes: int, inner_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.lin1 = nn.Linear(hid_dim, inner_dim)
        self.lin2 = nn.Linear(inner_dim, num_classes)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.zeros_(self.lin1.bias)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, h):
        """Return the class logits and the intermediate representation."""
        emb = F.relu(self.lin1(h))
        emb = F.dropout(emb, p=self.dropout, training=self.training)
        logits = self.lin2(emb)
        return logits, emb

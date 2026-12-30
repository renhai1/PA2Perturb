"""GNN encoders used by the downstream tasks."""

from .GAT import GAT
from .GCN import GCN
from .GIN import GIN
from .GraphSAGE import GraphSAGE

__all__ = ["GCN", "GAT", "GIN", "GraphSAGE"]

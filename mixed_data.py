"""Mixed datasets Cora-P / Cora-F (Appendix, "Datasets and GNN Models").

Disjoint union of two graphs: nodes and edges merged, original class labels
preserved (second graph's labels offset into a disjoint label space), node
features zero-padded to the common dimensionality.
"""

import os

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, Flickr

PARTS = {'Cora-P': ('Cora', 'PubMed'), 'Cora-F': ('Cora', 'Flickr')}


def _load_part(name, transform):
    if name == 'Flickr':
        ds = Flickr(root='./data/Flickr/', transform=transform)
    else:
        ds = Planetoid(root='./data/Planetoid', name=name, transform=transform)
    return ds[0], ds.num_classes


def load_mixed(name, transform, device):
    cache_dir = './data/Mixed'
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f'{name}.pt')
    if os.path.exists(cache):
        blob = torch.load(cache, weights_only=True)
        data = Data(x=blob['x'], edge_index=blob['edge_index'], y=blob['y'])
        return data.to(device), int(blob['num_classes'])

    n1, n2 = PARTS[name]
    d1, c1 = _load_part(n1, transform)
    d2, c2 = _load_part(n2, transform)
    dim = max(d1.x.size(1), d2.x.size(1))
    x1 = F.pad(d1.x, (0, dim - d1.x.size(1)))
    x2 = F.pad(d2.x, (0, dim - d2.x.size(1)))
    x = torch.cat([x1, x2], dim=0)
    edge_index = torch.cat([d1.edge_index, d2.edge_index + d1.num_nodes], dim=1)
    y = torch.cat([d1.y, d2.y + c1])
    num_classes = c1 + c2
    torch.save({'x': x, 'edge_index': edge_index, 'y': y,
                'num_classes': num_classes}, cache)
    data = Data(x=x, edge_index=edge_index, y=y)
    return data.to(device), num_classes

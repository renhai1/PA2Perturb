"""Sparse neighborhoods for region construction and Appendix sampled execution."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
import torch


SAMPLED = {'ogbn-arxiv', 'Reddit'}
FANOUTS = (15, 10)
BATCH_SIZE = 1024
QUERY_BATCH_SIZE = 50


@dataclass
class Sample:
    nodes: torch.Tensor
    edges: torch.Tensor
    size: int  # roots are the first rows


class Neighborhood:
    """Incoming CSR adjacency. Sampling needs no PyG compiled extensions."""

    def __init__(self, edge_index, n):
        self.device = edge_index.device
        src, dst = edge_index.detach().cpu().numpy()
        matrix = csr_matrix((np.ones(len(src), dtype=np.int8), (dst, src)), shape=(n, n))
        matrix.sort_indices()
        self.ptr, self.indices = matrix.indptr, matrix.indices
        self.n = n

    def neighbors(self, node):
        return self.indices[self.ptr[node]:self.ptr[node + 1]]

    def neighborhood(self, seeds, hops, minimum=0, maximum=None):
        """BFS in distance order. Only expand past hops to meet a minimum size."""
        ordered = list(dict.fromkeys(int(v) for v in seeds))
        visited = set(ordered)
        frontier = ordered[:]
        depth = 0
        while frontier and (depth < hops or len(ordered) < minimum):
            if maximum is not None and len(ordered) >= maximum:
                break
            next_nodes = set()
            for v in frontier:
                next_nodes.update(self.neighbors(v).tolist())
            frontier = sorted(next_nodes - visited)
            ordered.extend(frontier)
            visited.update(frontier)
            depth += 1
        return torch.tensor(ordered[:maximum], device=self.device, dtype=torch.long)

    def induced(self, nodes):
        positions = {int(node): i for i, node in enumerate(nodes)}
        edges = [(positions[u], dest) for v, dest in positions.items()
                 for u in self.neighbors(v).tolist() if u in positions]
        return torch.tensor(edges, dtype=torch.long, device=self.device).reshape(-1, 2).T

    def _sample_incoming(self, roots, fanout, rng):
        """Sample uniformly without replacement, retaining low-degree neighborhoods."""
        start = self.ptr[roots]
        lengths = self.ptr[roots + 1] - start
        width = np.minimum(lengths, fanout)
        dst = np.repeat(roots, width)
        offsets = np.arange(len(dst)) - np.repeat(width.cumsum() - width, width)
        positions = np.repeat(start, width) + offsets
        large = lengths > fanout
        if large.any():
            # Floyd's algorithm, vectorized over all rows of degree > fanout.
            sizes = lengths[large, None]
            draws = rng.integers(0, sizes - fanout + np.arange(1, fanout + 1))
            for k in range(1, fanout):
                repeated = (draws[:, :k] == draws[:, k, None]).any(axis=1)
                draws[repeated, k] = sizes[repeated, 0] - fanout + k
            positions[np.repeat(large, width)] = (start[large, None] + draws).ravel()
        return self.indices[positions], dst

    def sample(self, roots, rng, *, keep_edges=None):
        """One batch. Explicit CIS connections can be retained in addition to fanouts."""
        centers = roots.detach().cpu().numpy().astype(np.int64, copy=False)
        if not len(centers) or len(np.unique(centers)) != len(centers):
            raise ValueError('Provide a nonempty set of distinct sampling roots')
        visited = np.zeros(self.n, dtype=bool)
        visited[centers] = True
        order = [centers]
        frontier = centers
        chunks = []
        for fanout in FANOUTS:
            src, dst = self._sample_incoming(frontier, fanout, rng)
            chunks.append(np.stack((src, dst)))
            frontier = np.unique(src[~visited[src]])
            visited[frontier] = True
            order.append(frontier)
            if not len(frontier):
                break
        if keep_edges is not None:
            extra = keep_edges.detach().cpu().numpy()
            order.append(np.unique(extra[~visited[extra]]))
            chunks.append(extra)
        nodes = np.concatenate(order)
        inverse = np.empty(self.n, dtype=np.int64)
        inverse[nodes] = np.arange(len(nodes))
        edges = inverse[np.concatenate(chunks, axis=1)]
        if keep_edges is not None:
            edges = np.unique(edges, axis=1)
        return Sample(torch.as_tensor(nodes, device=self.device),
                      torch.as_tensor(edges, device=self.device), len(centers))

    def batches(self, indices, rng, shuffle=False):
        if shuffle:
            indices = indices[torch.randperm(len(indices), device=indices.device)]
        for roots in indices.split(BATCH_SIZE):
            if len(roots):
                yield self.sample(roots, rng)


def local_queries(graph, hard_nodes, num_orig, seed):
    """Four batches for N_h=200. Duplicate local nodes so each center has its own mask."""
    rng = np.random.default_rng(seed)
    device = graph.x.device
    neighborhoods = Neighborhood(graph.edge_index, graph.num_nodes)
    for centers in hard_nodes.split(QUERY_BATCH_SIZE):
        ids, edges, offsets = [], [], []
        base = 0
        for v in centers.tolist():
            attached = neighborhoods.neighbors(v)
            attached = attached[attached >= num_orig]
            # Sample the vertex set, then recover the actual local subgraph. This
            # retains both directions and all original CIS attachments in the view.
            sample = neighborhoods.sample(centers.new_tensor([v]), rng)
            selected = sample.nodes.tolist()
            local = list(dict.fromkeys([*selected, *attached.tolist()]))
            offsets.append(base)
            ids.append(centers.new_tensor(local))
            edges.append(neighborhoods.induced(local) + base)
            base += len(local)
        nodes = torch.cat(ids)
        positions = centers.new_tensor(offsets)
        hard = torch.zeros(len(nodes), dtype=torch.bool, device=device)
        hard[positions] = True
        yield nodes, torch.cat(edges, 1), positions, hard, nodes < num_orig

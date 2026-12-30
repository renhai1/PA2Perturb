"""Convert a matching sparse GraphSAGE Reddit export to the PyG Reddit2 raw layout."""

import argparse
from array import array
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def class_id(label):
    if isinstance(label, list):
        if len(label) == 1:
            label = label[0]
        elif label.count(1) == 1 and label.count(0) == len(label) - 1:
            label = label.index(1)
        else:
            raise ValueError('Reddit requires a single class per node')
    return int(label)


def adjacency(path, index):
    """Retain one entry per direction even for an already symmetric edge list."""
    rows, cols = array('q'), array('q')
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            parts = line.partition('#')[0].split()
            if not parts:
                continue
            src = index[parts[0]]
            for v in parts[1:]:
                rows.append(src)
                cols.append(index[v])
    n = len(index)
    u, v = np.frombuffer(rows, dtype=np.int64), np.frombuffer(cols, dtype=np.int64)
    graph = sp.csr_matrix((np.ones(len(u), dtype=bool), (u, v)), shape=(n, n))
    return graph.maximum(graph.T).tocsr()


def convert(source, out):
    def read(name):
        with (source / f'reddit-{name}.json').open(encoding='utf-8') as handle:
            return json.load(handle)

    index = read('id_map')
    features = np.load(source / 'reddit-feats.npy', mmap_mode='r')
    if features.shape != (232965, 602) or sorted(index.values()) != list(range(len(features))):
        raise ValueError('Expected the Table II Reddit graph with 232,965 rows and 602 features')
    labels = {index[k]: class_id(v) for k, v in read('class_map').items()}
    if len(labels) != len(index) or set(labels.values()) != set(range(41)):
        raise ValueError('Expected a complete 41-class label map')
    roles = {'tr': [], 'va': [], 'te': []}
    for node in read('G')['nodes']:
        role = 'te' if node.get('test') else 'va' if node.get('val') else 'tr'
        roles[role].append(index[str(node['id'])])
    counts = tuple(map(len, roles.values()))
    if counts != (152410, 23699, 56856) or len(set().union(*roles.values())) != len(index):
        raise ValueError(f'Unexpected Reddit train/validation/test split {counts}')
    graph = adjacency(source / 'reddit-adjlist.txt', index)
    if graph.nnz != 23213838:
        raise ValueError(f'Expected 23,213,838 directed entries in sparse Reddit, got {graph.nnz}')
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / 'adj_full.npz', graph)
    np.save(out / 'feats.npy', features.astype(np.float32, copy=False))
    for name, mapping in [('class_map', labels), ('role', roles)]:
        with (out / f'{name}.json').open('w', encoding='utf-8') as handle:
            json.dump(mapping, handle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/Reddit/raw/reddit'))
    parser.add_argument('--out', type=Path, default=Path('data/Reddit2/raw'))
    args = parser.parse_args()
    convert(args.source, args.out)
    print(f'Wrote the sparse Reddit dataset to {args.out}')

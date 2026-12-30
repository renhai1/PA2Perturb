"""Paper configurations and seed-level summaries. No models run on import."""

import argparse
import csv
from itertools import permutations, product
import json
import logging
from pathlib import Path
import statistics

from experiment import canonical_config, dispatch, method_name
from protocol_config import MAIN_DATASETS, PROTOCOL, config_key, paper_defaults

SEEDS = [0, 1, 2, 3, 4]
DATASETS = list(MAIN_DATASETS)
MODELS = ['GCN', 'GraphSage', 'GAT', 'GIN']
ATTACKS = ['none', 'prune', 'od', 'rigbd']
TASKS = ['node', 'link', 'graph']
PRIMARY = ['sba-samp', 'sba-gen', 'gta', 'ugba', 'dpgba', 'spear', 'gnnfingers',
           'graphguard', 'gprompt-g', 'ours']
EXTENDED = ['gpl-gspf', 'gpl-gmp', 'gpl-prog', 'gpl-uniprompt', 'uhfbw', 'nfard',
            'pbbw', 'dw', 'patfinger', 'ours']
MATCHED = ['ugba', 'dpgba', 'spear', 'gnnfingers', 'graphguard', 'gpl-prog',
           'patfinger', 'gprompt-g', 'ours']
LARGE = ['ogbn-arxiv', 'Reddit', 'RomanEmpire', 'AmazonRatings']
ROBUST = ['sba-samp', 'gta', 'dpgba', 'spear', 'graphguard', 'gprompt-g', 'ours']
GRIDS = ['main', 'extended', 'matched', 'large', 'criterion', 'ablation', 'validity',
         'budget', 'sensitivity', 'robustness', 'transfer', 'crosstask', 'induced',
         'native', 'cost']


def _grid(name):
    if name == 'all':
        for grid in GRIDS:
            yield from _grid(grid)
    elif name == 'validation':
        variants = [{}, {'region_mode': 'random'}, {'constraints': 'off'}, {'prompt_mode': 'unified'}]
        for variant, attack in product(variants, ATTACKS):
            yield dict(dataset='Cora', model='GCN', attack=attack, **variant)
        for criterion, attack in product(('label', 'mmd'), ('none', 'rigbd')):
            yield dict(dataset='Cora', model='GCN', attack=attack, criterion=criterion)
    elif name == 'main':
        for d, g, m, a in product(DATASETS, MODELS, PRIMARY, ATTACKS):
            yield dict(dataset=d, model=g, method=m, attack=a)
    elif name in ('extended', 'matched'):
        for d, m in product(DATASETS, MATCHED if name == 'matched' else EXTENDED):
            yield dict(dataset=d, method=m, matched_fpr=name == 'matched')
    elif name == 'large':
        for d, a in product(LARGE, ATTACKS):
            yield dict(dataset=d, attack=a)
    elif name in ('ablation', 'criterion'):
        variants = ([{}, {'region_mode': 'random'}, {'constraints': 'off'}, {'prompt_mode': 'unified'}]
                    if name == 'ablation' else
                    [{'criterion': c} for c in ('full', 'label', 'mmd')] +
                    [{'method': 'control', 'control': c}
                     for c in ('cis-only', 'prompt-only', 'amplify-only')])
        for d, a, v in product(DATASETS, ('none', 'rigbd'), variants):
            yield dict(dataset=d, attack=a, tune_ablation=name == 'ablation', **v)
    elif name == 'validity':
        for d in DATASETS[:4]:
            yield dict(dataset=d, method='validity')
    elif name == 'budget':
        for d, a, n in product(DATASETS, ('none', 'rigbd'), (40, 80, 120, 160, 200)):
            methods = ['ours', 'spear', 'gprompt-g']
            if d == 'Citeseer':
                methods.extend(['sba-samp', 'gta', 'ugba', 'dpgba'])
            for m in methods:
                yield dict(dataset=d, attack=a, total_select=n, method=m)
    elif name == 'sensitivity':
        scales = (0.01, 0.1, 1.0, 10.0, 100.0)
        scans = {'zeta': [1.0, 1.5, 2.0, 2.5, 3.0],
                 'alpha': [0.01, 0.025, 0.05, 0.075, 0.10],
                 'sigma': [0.1, 0.5, 1.0, 2.0, 5.0],
                 'tau_s': [0.5, 0.6, 0.7, 0.8, 0.9],
                 'tau_d': [0.1, 0.2, 0.3, 0.4, 0.5],
                 'K_hop': [1, 2, 3, 4, 5]}
        for d, a in product(['Cora', 'Citeseer', 'Flickr'], ('none', 'rigbd')):
            for b, g in product(scales, scales):
                yield dict(dataset=d, attack=a, beta=b, gamma=g)
            for key, values in scans.items():
                for v in values:
                    yield {'dataset': d, 'attack': a, key: v}
    elif name == 'robustness':
        for d, m in product(('Cora', 'Flickr', 'Cora-P', 'Cora-F'), ROBUST):
            for ratio in (0.0, 0.2, 0.4, 0.6, 0.8):
                yield dict(dataset=d, method=m, attack='prune', attack_ratio=ratio)
            if d in ('Cora', 'Flickr'):
                yield dict(dataset=d, method=m, attack='finetune')
    elif name == 'transfer':
        for d, task, (src, dst) in product(DATASETS, TASKS, permutations(MODELS, 2)):
            yield dict(dataset=d, method='transfer', task=task, model=src,
                       surrogate_model=src, suspect_model=dst)
    elif name == 'crosstask':
        for d, model, (src, dst) in product(DATASETS, MODELS, permutations(TASKS, 2)):
            yield dict(dataset=d, model=model, method='crosstask', source_task=src, target_task=dst)
    elif name == 'induced':
        for d, g, task, m in product(DATASETS, MODELS, ['link', 'graph'], PRIMARY):
            yield dict(dataset=d, model=g, task=task, method=m)
    elif name == 'native':
        for g in MODELS:
            yield dict(model=g, method='task-link', task='link', link_dataset='ogbl-collab')
            yield dict(model=g, method='task-graph', task='graph', graph_dataset='ogbg-ppa')
    elif name == 'cost':
        for d, m in product([*DATASETS[:4], *LARGE[:2]],
                            ['sba-samp', 'spear', 'gnnfingers', 'gpl-prog', 'patfinger', 'ours']):
            yield dict(dataset=d, method=m, n_positive=1, n_clean=1, n_trials=1)
    else:
        raise ValueError(name)


def build_grid(name):
    defaults = paper_defaults()
    seen, configs = set(), []
    for overrides in _grid(name):
        cfg = vars(canonical_config(argparse.Namespace(**{**defaults, **overrides})))
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def run_rows(configs, seeds, out_path, *, resume=False, dry_run=False):
    path = Path(out_path)
    done, rows = {}, []
    defaults = paper_defaults()
    if resume and path.exists():
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                entry = json.loads(line)
                if entry.get('protocol') == PROTOCOL:
                    done[config_key(entry['config'])] = entry
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    for config in configs:
        for seed in seeds:
            cfg = canonical_config(argparse.Namespace(**{**defaults, **config, 'seed': seed}))
            key = config_key(vars(cfg))
            if key in done:
                rows.append(done[key])
                continue
            if dry_run:
                print({k: v for k, v in vars(cfg).items() if k in ('dataset', 'method', 'model',
                       'attack', 'task', 'seed') or v != defaults.get(k)})
                continue
            print(f'{method_name(cfg)} {cfg.dataset} {cfg.model} {cfg.attack} seed={seed}', flush=True)
            try:
                result = dispatch(cfg)
                record = json.dumps(result, allow_nan=False)
                with path.open('a', encoding='utf-8') as handle:
                    handle.write(record + '\n')
                rows.append(result)
            except Exception:
                failures += 1
                logging.exception('Configuration failed: %s', vars(cfg))
    if failures:
        raise RuntimeError(f'{failures} failed configurations. Successful records are in {path}')
    return rows


def rates(record):
    """VSR is P(decision=1 | protected). The clean population contributes only to FPR."""
    if 'vsr' in record:
        return record['vsr'], record['fpr']
    if 'decision_suspect' in record:
        return float(record['decision_suspect']), statistics.mean(record['decision_clean'])
    return (float(record['illegal']['verdict'] == 'CONFIRMED INFRINGEMENT'),
            statistics.mean(c['verdict'] == 'CONFIRMED INFRINGEMENT' for c in record['clean']))


def _correct(record):
    return rates(record)[0]


def _fp(record):
    return rates(record)[1]


METRICS = {'VSR': 'vsr', 'FPR': 'fpr', 'CAR': 'car', 'clean_CAR': 'clean_car',
           'legal_acc': 'legal_acc', 'Hits@50': 'hits_at_50', 'clean_Hits@50': 'clean_hits_at_50',
           'graph_accuracy': 'graph_accuracy', 'clean_graph_accuracy': 'clean_graph_accuracy',
           'edge_accuracy': 'edge_accuracy', 'clean_edge_accuracy': 'clean_edge_accuracy'}
TIMES = ['surrogate', 'region', 'bilevel', 'offline', 'verification', 'total']


def aggregate(rows, csv_path):
    """One observation per distinct seed. Separate every configuration and protocol."""
    groups = {}
    for r in rows:
        if not any(k in r for k in ('vsr', 'decision_suspect', 'illegal')):
            continue
        cfg = r['config']
        fields = dict(config_key(cfg))
        fields.pop('seed', None)
        fields['method'] = r['method']
        fields['protocol'] = r.get('protocol', 'legacy')
        groups.setdefault(tuple(sorted(fields.items())), {})[cfg['seed']] = r
    if not groups:
        return
    keys = sorted({k for key in groups for k, _ in key})
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        columns = [col for m in METRICS for col in (m, m + '_std')]
        writer = csv.DictWriter(handle, fieldnames=keys + ['n_runs', *columns, *[k + '_s' for k in TIMES]])
        writer.writeheader()
        for key, runs in sorted(groups.items(), key=lambda item: str(item[0])):
            out = dict(key)
            out['n_runs'] = len(runs)
            for name, field in METRICS.items():
                if name in ('VSR', 'FPR'):
                    values = [rates(r)[int(name == 'FPR')] for r in runs.values()]
                else:
                    values = [r[field] for r in runs.values() if r.get(field) is not None]
                if values:
                    out[name] = statistics.mean(values)
                    out[name + '_std'] = statistics.stdev(values) if len(values) > 1 else None
            for field in TIMES:
                times = [r['timing'][field] for r in runs.values() if field in r.get('timing', {})]
                if times:
                    out[field + '_s'] = statistics.mean(times)
            writer.writerow(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--grid', default='validation', choices=['validation', *GRIDS, 'all'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--datasets', nargs='+')
    p.add_argument('--models', nargs='+')
    p.add_argument('--methods', nargs='+')
    p.add_argument('--attacks', nargs='+')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--aggregate-only', action='store_true')
    p.add_argument('--results', default='results/paper.jsonl')
    p.add_argument('--summary', default='results/paper_summary.csv')
    args = p.parse_args()
    if args.aggregate_only:
        with open(args.results, encoding='utf-8') as handle:
            aggregate([json.loads(line) for line in handle], args.summary)
        return
    cfgs = build_grid(args.grid)
    if args.datasets:
        cfgs = [c for c in cfgs if next((c[key] for key in ('link_dataset', 'graph_dataset')
                                        if c[key] != 'induced'), c['dataset']) in args.datasets]
    for field in ('model', 'method', 'attack'):
        values = getattr(args, field + 's')
        if values:
            cfgs = [c for c in cfgs if c[field] in values]
    print(f'grid={args.grid}: {len(cfgs)} configurations x {len(args.seeds)} seeds')
    rows = run_rows(cfgs, args.seeds, args.results, resume=args.resume, dry_run=args.dry_run)
    if rows and not args.dry_run:
        # Include earlier batches from the same output file.
        with open(args.results, encoding='utf-8') as handle:
            aggregate((json.loads(line) for line in handle), args.summary)


if __name__ == '__main__':
    main()

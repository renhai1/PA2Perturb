"""Run a single configuration and append one record with per-population rates."""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from protocol_config import PROTOCOL, add_arguments
from pipeline import run_pipeline
from verification import timestamp
from baselines import REGISTRY, run_baseline
from experiments import (calibration, controls, cross_task,
                         robustness_curves, task_verify, transfer, validity)


EXPERIMENTS = {
    'transfer': transfer.run,
    'robustness': robustness_curves.run,
    'task-link': task_verify.run_link,
    'task-graph': task_verify.run_graph,
    'crosstask': cross_task.run,
    'control': lambda cfg: controls.run(cfg, cfg.control),
    'validity': validity.run,
    'calibration': calibration.run,
}


def method_name(cfg):
    if cfg.method == 'control':
        return f'control-{cfg.control}'
    if cfg.method != 'ours':
        return cfg.method
    name = 'ours'
    if cfg.region_mode == 'random':
        name += '-R'
    if cfg.constraints == 'off':
        name += '-E'
    if cfg.prompt_mode == 'unified':
        name += '-P'
    return name


def canonical_config(cfg):
    """Record the actual task and dataset even when selected via a legacy CLI alias."""
    updated = vars(cfg).copy()
    if cfg.method in ('task-link', 'task-graph'):
        updated['task'] = cfg.method.split('-')[1]
    elif cfg.method == 'crosstask':
        updated['task'] = cfg.target_task
    if updated['task'] == 'link' and cfg.link_dataset not in ('induced', 'Cora'):
        updated['dataset'] = cfg.link_dataset
    if updated['task'] == 'graph' and cfg.graph_dataset != 'induced':
        updated['dataset'] = cfg.graph_dataset
    return argparse.Namespace(**updated)


def validate_task(cfg):
    """Do not label a node-only implementation as an edge or graph result."""
    if cfg.tune_ablation and (cfg.method != 'ours' or cfg.task != 'node'):
        raise ValueError('--tune_ablation applies to node-level PA2Perturb variants only')
    if cfg.task == 'node':
        return
    if cfg.attack != 'none':
        raise ValueError('The paper defense configurations are for node classification')
    native = ((cfg.task == 'link' and cfg.link_dataset not in ('induced', 'Cora'))
              or (cfg.task == 'graph' and cfg.graph_dataset != 'induced'))
    if cfg.method in ('ours', 'task-link', 'task-graph', 'transfer'):
        if native and (cfg.constraints != 'on' or cfg.region_mode != 'context'
                       or cfg.prompt_mode != 'dual'):
            raise ValueError('The native task adapters implement the full protection method')
        return
    induced = {'crosstask', 'sba-samp', 'sba-gen', 'gta', 'ugba', 'dpgba', 'spear',
               'gnnfingers', 'graphguard', 'gprompt-g'}
    if native or cfg.method not in induced:
        raise ValueError(f'{cfg.method} does not implement this {cfg.task} task')


def dispatch(cfg):
    cfg = canonical_config(cfg)
    validate_task(cfg)
    start = timestamp(cfg)
    if cfg.method in REGISTRY:
        result = run_baseline(cfg)
    elif cfg.method in EXPERIMENTS:
        result = EXPERIMENTS[cfg.method](cfg)
    elif cfg.method == 'ours':
        result = run_pipeline(cfg) if cfg.task == 'node' else task_verify.run(cfg)
    else:
        raise ValueError(f'Unknown method {cfg.method!r}')
    result['method'] = method_name(cfg)
    result['protocol'] = PROTOCOL
    timing = result.setdefault('timing', {})
    timing['total'] = timestamp(cfg) - start
    if 'vsr' in result:
        evaluation = ('legal', 'protected', 'clean', 'calibration', 'independent', 'partial',
                      'query_build')
        if cfg.method == 'ours' and cfg.task == 'node' and not cfg.tune_ablation:
            timing['offline'] = sum(timing[k] for k in ('surrogate', 'region', 'bilevel'))
        else:
            timing['offline'] = max(0.0, timing['total'] - sum(timing.get(k, 0.0) for k in evaluation))
    return result


def main():
    parser = argparse.ArgumentParser(description='PA2Perturb single configuration')
    add_arguments(parser)
    parser.add_argument('--out', type=str, default='results/paper.jsonl')
    args = parser.parse_args()
    if args.method not in {*REGISTRY, *EXPERIMENTS, 'ours'}:
        parser.error(f'Unknown method {args.method!r}')
    Path('logs').mkdir(exist_ok=True)
    path = Path('logs') / f'experiment_{datetime.now():%Y%m%d_%H%M%S}.log'
    logging.basicConfig(filename=path, level=logging.INFO)
    result = dispatch(args)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(result, allow_nan=False) + '\n')
    summary = {k: result[k] for k in ('method', 'car', 'clean_car', 'hits_at_50',
                                       'clean_hits_at_50', 'graph_accuracy', 'clean_graph_accuracy',
                                       'edge_accuracy', 'clean_edge_accuracy', 'metric') if k in result}
    print(json.dumps(summary))


if __name__ == '__main__':
    main()

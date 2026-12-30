"""Shared paper settings for the CLI, batch runs and standalone result readers."""

import argparse


PROTOCOL = 'paper-v1'
ENCODER_NAMES = ('GCN', 'GAT', 'GraphSage', 'GraphSAGE', 'GIN')
MAIN_DATASETS = ('Cora', 'Citeseer', 'PubMed', 'Flickr', 'Cora-P', 'Cora-F')
HETERO = ['RomanEmpire', 'AmazonRatings', 'Minesweeper', 'Tolokers', 'Questions']
WEBKB = ['Texas', 'Wisconsin', 'Cornell']


def canonical_dataset(name):
    return {'Pubmed': 'PubMed', 'CiteSeer': 'Citeseer', 'Roman-empire': 'RomanEmpire',
            'Amazon-ratings': 'AmazonRatings'}.get(name, name)


def add_arguments(parser):
    parser.add_argument('--method', type=str, default='ours',
                        help='ours (variants via switches) or a baseline name')
    parser.add_argument('--asr_threshold', type=float, default=0.5,
                        help='ASR confirmation threshold for backdoor baselines')
    parser.add_argument('--poison_budget', type=int, default=None,
                        help='optional baseline override, otherwise use --total_select')
    parser.add_argument('--baseline_protocol', default='native', choices=['unified', 'native'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--model', default='GCN', choices=ENCODER_NAMES)
    parser.add_argument('--surrogate_model', choices=ENCODER_NAMES,
                        help='local surrogate, reference and calibration backbone')
    parser.add_argument('--suspect_model', choices=ENCODER_NAMES,
                        help='held-out backbone for transfer')
    parser.add_argument('--ae_epochs', type=int, default=100)
    parser.add_argument('--task', default='node', choices=['node', 'link', 'graph'])
    parser.add_argument('--source_task', default='node', choices=['node', 'link', 'graph'])
    parser.add_argument('--target_task', default='link', choices=['node', 'link', 'graph'])
    parser.add_argument('--graph_dataset', default='induced',
                        help='induced, ogbg-ppa or an optional TUDataset name')
    parser.add_argument('--link_dataset', default='induced',
                        choices=['induced', 'Cora', 'ogbl-collab', 'ogbl-ddi',
                                 'Brazil', 'Europe', 'USA'])
    parser.add_argument('--calib_seeds', type=int, default=20)
    parser.add_argument('--matched_fpr', action='store_true', help='Table V, target 5%% FPR')
    parser.add_argument('--n_positive', type=int, default=10)
    parser.add_argument('--n_clean', type=int, default=10)
    parser.add_argument('--n_trials', type=int, default=100,
                        help='1 uses the complete query set for a single audit per model')
    parser.add_argument('--trial_fraction', type=float, default=0.8)
    parser.add_argument('--n_per_pop', type=int, default=10)
    parser.add_argument('--control', default='cis-only',
                        choices=['cis-only', 'prompt-only', 'amplify-only'])
    parser.add_argument('--min_graph_size', type=int, default=10)
    parser.add_argument('--max_graph_size', type=int, default=30)
    parser.add_argument('--pair_pool_size', type=int, default=4000)
    parser.add_argument('--max_region_size', type=int, default=64)
    parser.add_argument('--dataset', type=canonical_dataset, default='Cora',
                        choices=['Cora', 'PubMed', 'Citeseer', 'Flickr',
                                 'Cora-P', 'Cora-F', 'RomanEmpire', 'AmazonRatings',
                                 'Minesweeper', 'Tolokers', 'Questions', 'Actor',
                                 'Texas', 'Wisconsin', 'Cornell', 'Reddit',
                                 'ogbn-arxiv', 'ogbn-products'])
    parser.add_argument('--split', default='paper', choices=['paper', 'public', 'random'])
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--num_layer', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--train_lr', type=float, default=3e-3)
    parser.add_argument('--prompt_lr', type=float, default=1e-4)
    parser.add_argument('--cis_lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--surrogate_epochs', type=int, default=200)
    parser.add_argument('--total_select', type=int, default=200)
    parser.add_argument('--tau_s', type=float, default=0.7)
    parser.add_argument('--tau_d', type=float, default=0.3)
    parser.add_argument('--K_hop', type=int, default=2)
    parser.add_argument('--trigger_size', type=int, default=3)
    parser.add_argument('--prompt_init', type=str, default='mean',
                        choices=['identity', 'mean'])
    parser.add_argument('--beta', type=float, default=10.0)
    parser.add_argument('--gamma', type=float, default=10.0)
    parser.add_argument('--outer_epochs', type=int, default=200)
    parser.add_argument('--n_inner', type=int, default=10)
    parser.add_argument('--zeta', type=float, default=2.0)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--n_perm', type=int, default=1000)
    parser.add_argument('--label_threshold', type=float, default=None,
                        help='explicit override, default is the clean calibration 90th percentile')
    parser.add_argument('--tune_ablation', action='store_true',
                        help='select ablation weights on validation nodes before evaluation')
    parser.add_argument('--region_mode', type=str, default='context',
                        choices=['context', 'random'],
                        help='random = PA2Perturb-R ablation')
    parser.add_argument('--constraints', type=str, default='on',
                        choices=['on', 'off'],
                        help='off = PA2Perturb-E ablation (no W2/semantic loss)')
    parser.add_argument('--prompt_mode', type=str, default='dual',
                        choices=['dual', 'unified'],
                        help='unified = PA2Perturb-P ablation')
    parser.add_argument('--attack', type=str, default='none',
                        choices=['none', 'prune', 'od', 'rigbd', 'finetune'])
    parser.add_argument('--attack_ratio', type=float, default=0.1)
    parser.add_argument('--criterion', type=str, default='full',
                        choices=['full', 'label', 'mmd'])
    parser.add_argument('--rigbd_trials', type=int, default=20)
    parser.add_argument('--rigbd_drop', type=float, default=0.5)
    parser.add_argument('--convergence_tol', type=float, default=1e-5,
                        help='optional relative outer-loss tolerance, zero uses the full limit')
    parser.add_argument('--convergence_patience', type=int, default=5)


def paper_defaults():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return vars(parser.parse_args([]))


def config_key(cfg):
    """Hardware selection and the destination file do not define a paper setting."""
    return tuple(sorted((k, v) for k, v in cfg.items() if k not in ('out', 'device_id', 'no_cuda')))

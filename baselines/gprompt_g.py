"""Appendix Algorithm 2. Optimize one mean-initialized row on a fixed protected graph."""

from argparse import Namespace
import time

from node_models import device_for
from pipeline import build_perturbation, evaluate_protection, fit_fixed_prompt, initial_prompt


def prepare(cfg, device):
    full = Namespace(**{**vars(cfg), 'prompt_mode': 'dual', 'prompt_init': 'mean'})
    P = build_perturbation(full, device)
    unified = initial_prompt(full, P.data.x, P.hard_mask, mode='unified')
    P.prompt = fit_fixed_prompt(full, P, unified)
    return P


def run(cfg):
    start = time.perf_counter()
    if cfg.task in ('link', 'graph'):
        from experiments.task_verify import run_induced
        full = Namespace(**{**vars(cfg), 'prompt_mode': 'dual', 'prompt_init': 'mean'})
        P = build_perturbation(full, device_for(cfg))
        unified = Namespace(**{**vars(full), 'prompt_mode': 'unified'})
        result = run_induced(unified, cfg.task, cfg.task, P)
        result['config'] = vars(cfg).copy()
    else:
        P = prepare(cfg, device_for(cfg))
        result = evaluate_protection(cfg, P)
    result['method'] = 'gprompt-g'
    result['timing']['total'] = time.perf_counter() - start
    return result

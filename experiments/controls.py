"""Table XI component controls. The two decision ablations use --criterion."""

import time

from torch import nn

from node_models import device_for
from pipeline import (build_perturbation, evaluate_protection, fit_fixed_prompt,
                      initial_prompt, prepare_targets)


class AmplifyPrompt(nn.Module):
    def forward(self, x, hard_mask, zeta=1.0, *, original_mask=None):
        return x * zeta


def run(cfg, control):
    start = time.perf_counter()
    device = device_for(cfg)
    if control == 'cis-only':
        P = build_perturbation(cfg, device)
        P.prompt = None
    elif control in ('prompt-only', 'amplify-only'):
        P = prepare_targets(cfg, device)
        P.perturbed_data = P.data
        if control == 'prompt-only':
            prompt = initial_prompt(cfg, P.data.x, P.hard_mask, mode='dual')
            P.prompt = fit_fixed_prompt(cfg, P, prompt)
        else:
            P.prompt = AmplifyPrompt()
    else:
        raise ValueError(control)
    result = evaluate_protection(cfg, P)
    result['method'] = f'control-{control}'
    result['timing']['total'] = time.perf_counter() - start
    return result

"""Fig. 4. Fixed protection with five pruning fractions and clean fine-tuning."""

import time
from argparse import Namespace

from node_models import device_for
from pipeline import build_perturbation, evaluate_protection

PRUNE_RATIOS = (0.0, 0.2, 0.4, 0.6, 0.8)


def run(cfg):
    start = time.perf_counter()
    P = build_perturbation(cfg, device_for(cfg))

    def condition(attack, ratio=0.0):
        local = Namespace(**{**vars(cfg), 'attack': attack, 'attack_ratio': ratio})
        result = evaluate_protection(local, P)
        return {key: result[key] for key in ('vsr', 'fpr', 'car', 'threshold')}

    curve = [{'ratio': ratio, **condition('prune', ratio)} for ratio in PRUNE_RATIOS]
    return {'method': 'robustness', 'config': vars(cfg),
            'metric': {'prune_curve': curve, 'finetune_before': curve[0]['vsr'],
                       'finetune_after': condition('finetune')['vsr']},
            'timing': {'total': time.perf_counter() - start}}

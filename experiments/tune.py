"""Select among candidate ablation settings using only the validation split."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from node_models import device_for, fit_service, role_config
from pipeline import add_arguments, build_perturbation
from verification import model_seed, seed_all


def validation_accuracy(cfg):
    device = device_for(cfg)
    P = build_perturbation(cfg, device)
    seed_all(model_seed(cfg.seed, 'legal', 0))
    model = fit_service(role_config(cfg, 'legal'), device, P.perturbed_data, P.train_idx,
                        P.num_classes)
    return model.accuracy(cfg, P.data, P.data.val_mask.nonzero().flatten())


def select_weights(cfg, weights=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """The manuscript specifies validation tuning but leaves the selection metric open."""
    settings = []
    gamma_values = weights if cfg.constraints == 'on' else [cfg.gamma]
    for beta in weights:
        for gamma in gamma_values:
            candidate = argparse.Namespace(**{**vars(cfg), 'beta': beta, 'gamma': gamma})
            settings.append((validation_accuracy(candidate), beta, gamma))
    return max(settings, key=lambda point: point[0])


def main():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.add_argument('--weights', nargs='+', type=float, default=[0.01, 0.1, 1, 10, 100])
    cfg = parser.parse_args()
    score, beta, gamma = select_weights(cfg, cfg.weights)
    print(f'Validation accuracy {score:.4f} at beta={beta:g} gamma={gamma:g}')


if __name__ == '__main__':
    main()

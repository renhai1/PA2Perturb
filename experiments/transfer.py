"""Table IX and the appendix edge/graph cross-architecture comparisons."""

from pipeline import run_pipeline
from experiments import task_verify


def run(cfg):
    # The local architecture is kept fixed by role_config for legal and calibration.
    if cfg.task == 'node':
        return run_pipeline(cfg)
    return task_verify.run(cfg)

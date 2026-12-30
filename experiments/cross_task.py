"""Fig. 6. The six directed transfers share the node protection for a given seed."""

from experiments.task_verify import run_induced


def run(cfg):
    if cfg.source_task == cfg.target_task:
        raise ValueError('Cross-task transfer requires different source and target tasks')
    return run_induced(cfg, cfg.source_task, cfg.target_task)

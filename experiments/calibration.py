"""Appendix XIV. Calibrate using independent local clean models, then freeze."""

from argparse import Namespace

from pipeline import run_pipeline


def run(cfg):
    local = Namespace(**{**vars(cfg), 'label_threshold': None})
    result = run_pipeline(local)
    result['method'] = 'calibration'
    result['metric'].update(chosen_threshold=result['threshold'], eval_vsr=result['vsr'],
                            eval_fpr=result['fpr'])
    return result

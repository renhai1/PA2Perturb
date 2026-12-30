"""Local adaptations of the comparison methods using shared training and evaluation."""

from baselines import (sba, gprompt_g, ugba, dpgba, spear, persistence, nfard,
                       hua, gta, graphguard, gnnfingers, gpl, patfinger,
                       domain_watermark)

REGISTRY = {
    'sba-samp': lambda cfg: sba.run(cfg, 'samp'),
    'sba-gen': lambda cfg: sba.run(cfg, 'gen'),
    'gprompt-g': gprompt_g.run,
    'ugba': ugba.run,
    'dpgba': dpgba.run,
    'spear': spear.run,
    'pbbw': persistence.run,
    'uhfbw': hua.run,
    'dw': domain_watermark.run,
    'persistence': persistence.run,
    'nfard': nfard.run,
    'hua': hua.run,
    'gta': gta.run,
    'graphguard': graphguard.run,
    'gnnfingers': gnnfingers.run,
    'patfinger': patfinger.run,
    'domain-watermark': domain_watermark.run,
}

for _k in ['gpf', 'gpf-plus', 'gprompt', 'gspf', 'gmp', 'prog', 'uniprompt', 'allinone', 'gppt', 'multigprompt', 'supt']:
    REGISTRY[f'gpl-{_k}'] = (lambda kk: lambda cfg: gpl.run(cfg, kk))(_k)


def run_baseline(cfg):
    return REGISTRY[cfg.method](cfg)

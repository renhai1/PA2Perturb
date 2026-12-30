"""Black-box decisions and benchmark populations (Eqs. 21–24, Appendix XIV–XVI)."""

import random
import time

import numpy as np
import torch
from sklearn.metrics.pairwise import rbf_kernel


CONFIRMED = 'CONFIRMED INFRINGEMENT'
REJECTED = 'NO INFRINGEMENT'
ROLES = ('legal', 'calibration', 'protected', 'clean', 'independent', 'partial')


def timestamp(cfg):
    """Assign asynchronous CUDA work to the phase that submitted it."""
    if not cfg.no_cuda and torch.cuda.is_initialized():
        torch.cuda.synchronize(cfg.device_id)
    return time.perf_counter()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def model_seed(seed, role, index):
    """Use disjoint streams, also when a different suspect backbone is selected."""
    if not 0 <= index < 10000:
        raise ValueError('Model index must be between 0 and 9999')
    return (seed + 1) * 100000 + ROLES.index(role) * 10000 + index


def compute_mmd(X, Y, gamma=0.5):
    """Biased squared MMD, including the diagonal as in Eq. (22)."""
    xx = rbf_kernel(X, X, gamma=gamma)
    yy = rbf_kernel(Y, Y, gamma=gamma)
    xy = rbf_kernel(X, Y, gamma=gamma)
    return float(xx.mean() + yy.mean() - 2 * xy.mean())


def permutation_test(x, y, n_perm=1000, gamma=0.5, rng=None):
    """Compute one pooled kernel and reuse it across all B label shuffles."""
    if len(x) == 0 or len(y) == 0 or n_perm < 1 or gamma <= 0:
        raise ValueError('MMD requires two samples, a positive bandwidth and B >= 1')
    rng = np.random if rng is None else rng
    n, m = len(x), len(y)
    pooled = np.vstack((x, y)).astype(np.float64, copy=False)
    kernel = rbf_kernel(pooled, gamma=gamma)
    # All contrasts sum to zero. Removing the constant improves precision for ties.
    kernel -= 1.0
    weights = np.r_[np.full(n, 1.0 / n), np.full(m, -1.0 / m)]
    observed = float(weights @ kernel @ weights)
    count = 0
    for start in range(0, n_perm, 256):
        batch = np.stack([rng.permutation(weights)
                          for _ in range(min(256, n_perm - start))])
        scores = np.einsum('ij,ij->i', batch @ kernel, batch)
        count += np.count_nonzero(scores >= observed - 32 * np.finfo(float).eps)
    return max(0.0, observed), float(count / n_perm)


def classify_verdict(a_label, p_value, alpha, label_threshold, criterion='full'):
    """The two tests determine a binary decision. Error types require ground truth."""
    if criterion not in ('full', 'label', 'mmd'):
        raise ValueError(criterion)
    if criterion != 'mmd' and label_threshold is None:
        raise ValueError('Calibrate the label threshold before verification')
    label_ok = criterion == 'mmd' or a_label >= label_threshold
    mmd_ok = criterion == 'label' or p_value > alpha
    return CONFIRMED if label_ok and mmd_ok else REJECTED


def _array(output):
    if torch.is_tensor(output):
        output = output.detach().cpu().numpy()
    return np.asarray(output)


def _labels(predictions):
    return predictions if predictions.ndim == 1 else predictions.argmax(axis=1)


def compare_outputs(reference, suspect, cfg, rng=None, *, agreement_only=False):
    """Accept aligned class probabilities, or class IDs for label-only auditing."""
    reference, suspect = _array(reference), _array(suspect)
    if len(reference) != len(suspect) or not len(reference):
        raise ValueError('Provide matching nonempty target sets')
    agreement = float(np.mean(_labels(reference) == _labels(suspect)))
    mmd = p = None
    if not agreement_only and cfg.criterion != 'label':
        if reference.ndim != 2 or reference.shape != suspect.shape:
            raise ValueError('Joint and MMD decisions require two N x C probability matrices')
        if cfg.sigma <= 0:
            raise ValueError('sigma must be positive')
        mmd, p = permutation_test(reference, suspect, cfg.n_perm,
                                  1.0 / (2 * cfg.sigma ** 2), rng)
    return {'agreement': agreement, 'mmd': mmd, 'p': p}


def verify_outputs(reference, suspect, cfg, threshold=None, rng=None):
    """Deployment uses one decision over all targets, never a vote over batches."""
    stats = compare_outputs(reference, suspect, cfg, rng)
    threshold = cfg.label_threshold if threshold is None else threshold
    stats['verdict'] = classify_verdict(stats['agreement'], stats['p'], cfg.alpha,
                                        threshold, cfg.criterion)
    return stats


def _trial_indices(cfg, n, rng):
    if cfg.n_trials < 1:
        raise ValueError('n_trials must be positive')
    if cfg.n_trials == 1:
        yield np.arange(n)
        return
    if not 0 < cfg.trial_fraction < 1:
        raise ValueError('trial_fraction must be in (0, 1)')
    size = max(1, int(n * cfg.trial_fraction))
    for _ in range(cfg.n_trials):
        yield np.sort(rng.choice(n, size=size, replace=False))


def matched_threshold(scores, alpha):
    """Tightest attainable empirical FPR <= 5% using the joint rule (ties included)."""
    eligible = sorted((s['agreement'] for s in scores if s['p'] > alpha), reverse=True)
    allowed = len(scores) // 20
    if len(eligible) <= allowed:
        return 0.0
    return float(np.nextafter(eligible[allowed], np.inf))


def _trial_stats(cfg, reference, suspect, rng, scalar_score, calibrating=False):
    """OD can abstain on removed targets. Keep the paired positions identical."""
    if len(reference) != len(suspect):
        raise ValueError('Inconsistent query target count')
    valid = np.isfinite(suspect.reshape(len(suspect), -1)).all(1)
    valid &= np.isfinite(reference.reshape(len(reference), -1)).all(1)
    paired = np.flatnonzero(valid)
    if not len(paired):
        # No surviving target provides no positive evidence. Exclude from fitting.
        if calibrating:
            raise ValueError('Calibration has no surviving targets')
        return [{'missing': True}] * cfg.n_trials, 0, None
    full_agreement = None
    if scalar_score is None:
        full_agreement = float(np.mean(_labels(reference[paired]) == _labels(suspect[paired])))
    # Each independent calibration model contributes one full-query statistic.
    # Repeated subsampling is only for estimating rates on held-out models.
    # Draw all subsets first so the MMD permutations cannot change the subsets
    # used by the full decision relative to the label-only control.
    subsets = ([np.arange(len(paired))] if calibrating
               else list(_trial_indices(cfg, len(paired), rng)))
    stats = []
    for subset in subsets:
        idx = paired[subset]
        if scalar_score is not None:
            stats.append({'score': float(scalar_score(reference, suspect, idx))})
        else:
            stats.append(compare_outputs(reference[idx], suspect[idx], cfg, rng,
                                         agreement_only=calibrating and not cfg.matched_fpr))
    return stats, len(paired), full_agreement


def evaluate_populations(cfg, train, predict, utility=None, *, scalar_score=None,
                         scalar_threshold=None, extra_roles=(), utility_name='car'):
    """Fit a local threshold before auditing held-out models.

    train(role, index) returns a model. predict(model) returns aligned readouts.
    utility(model, role) is evaluated separately on unmodulated test inputs.
    Predictions are reused across target subsets. Rates count trials per population.
    """
    if min(cfg.n_positive, cfg.n_clean, cfg.n_trials) < 1:
        raise ValueError('Positive and negative models and trials must be nonempty')
    if cfg.matched_fpr and (cfg.alpha != 0.05 or cfg.criterion != 'full'):
        raise ValueError('Matched FPR uses the full rule at alpha=0.05')
    timing = {}

    def fit(role, i):
        seed_all(model_seed(cfg.seed, role, i))
        return train(role, i)

    started = timestamp(cfg)
    legal = fit('legal', 0)
    reference_start = timestamp(cfg)
    reference = _array(predict(legal))
    reference_time = timestamp(cfg) - reference_start
    if not len(reference):
        raise ValueError('The verification target set is empty')
    legal_utility = float(utility(legal, 'legal')) if utility else None
    timing['legal'] = timestamp(cfg) - started
    del legal

    threshold = cfg.label_threshold if scalar_score is None else scalar_threshold
    calibration = []
    started = timestamp(cfg)
    if cfg.matched_fpr or (scalar_score is None and threshold is None and cfg.criterion != 'mmd'):
        if cfg.calib_seeds < 1:
            raise ValueError('A separate clean calibration set is required')
        for i in range(cfg.calib_seeds):
            model = fit('calibration', i)
            outputs = _array(predict(model))
            rng = np.random.default_rng(model_seed(cfg.seed, 'calibration', i))
            stats, _, _ = _trial_stats(cfg, reference, outputs, rng, scalar_score, True)
            calibration.extend(stats)
            del model
        if scalar_score is not None:
            threshold = float(np.quantile([s['score'] for s in calibration], 0.95))
        elif cfg.matched_fpr:
            threshold = matched_threshold(calibration, cfg.alpha)
        else:
            threshold = float(np.quantile([s['agreement'] for s in calibration], 0.90))
    timing['calibration'] = timestamp(cfg) - started

    def positive(stat):
        if stat.get('missing'):
            return False
        if scalar_score is not None:
            return stat['score'] >= threshold
        return classify_verdict(stat['agreement'], stat['p'], cfg.alpha,
                                threshold, cfg.criterion) == CONFIRMED

    populations = {}
    query_times = []
    for role in ('protected', 'clean', *extra_roles):
        n_models = cfg.n_positive if role == 'protected' else cfg.n_clean
        records = []
        started = timestamp(cfg)
        for i in range(n_models):
            model = fit(role, i)
            value = float(utility(model, role)) if utility and role in ('protected', 'clean') else None
            rng = np.random.default_rng(model_seed(cfg.seed, role, i))
            query_start = timestamp(cfg)
            outputs = _array(predict(model))
            readout_time = timestamp(cfg) - query_start
            decision_start = timestamp(cfg)
            stats, available, agreement = _trial_stats(cfg, reference, outputs, rng, scalar_score)
            hits = sum(positive(s) for s in stats)
            query_times.append(readout_time + (timestamp(cfg) - decision_start) / len(stats))
            record = dict(seed=model_seed(cfg.seed, role, i), confirmed=hits, trials=len(stats),
                          rate=hits / len(stats), available=available, agreement=agreement,
                          utility=value)
            if len(stats) == 1:
                record.update(stats[0], verdict=CONFIRMED if hits else REJECTED)
            elif scalar_score is not None and available:
                record['mean_score'] = float(np.mean([s['score'] for s in stats]))
            records.append(record)
            del model
        timing[role] = timestamp(cfg) - started
        populations[role] = records

    def average(role, key):
        return float(np.mean([r[key] for r in populations[role]]))

    timing['reference_readout'] = reference_time
    timing['verification'] = reference_time + float(np.mean(query_times))
    vsr, fpr = average('protected', 'rate'), average('clean', 'rate')
    result = dict(config=vars(cfg).copy(), threshold=threshold, n_targets=len(reference),
                  vsr=vsr, fpr=fpr, populations=populations, timing=timing,
                  metric={'vsr': vsr, 'fpr': fpr, 'threshold': threshold})
    if calibration:
        result['calibration'] = dict(
            seeds=[model_seed(cfg.seed, 'calibration', i) for i in range(cfg.calib_seeds)],
            n_scores=len(calibration))
        if cfg.matched_fpr:
            result['calibration']['fpr'] = float(np.mean([positive(s) for s in calibration]))
        else:
            result['calibration']['agreements'] = [s['agreement'] for s in calibration]
    if utility:
        result[utility_name] = average('protected', 'utility')
        result['clean_' + utility_name] = average('clean', 'utility')
        result['legal_' + utility_name] = legal_utility
        if utility_name == 'car':
            result.update(full_test_car=result['car'], legal_acc=legal_utility,
                          clean_acc=result['clean_car'])
    if cfg.n_trials == 1 and cfg.n_positive == 1:
        result['illegal'] = populations['protected'][0]
        result['clean'] = populations['clean']
        result['decision_suspect'] = bool(result['illegal']['confirmed'])
        result['decision_clean'] = [bool(c['confirmed']) for c in result['clean']]
    return result

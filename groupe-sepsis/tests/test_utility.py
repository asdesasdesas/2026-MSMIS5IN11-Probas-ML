import numpy as np

from sepsis_ews.utility import UtilityContext, compute_prediction_utility


def _patient(n, first_label=None):
    y = np.zeros(n, int)
    if first_label is not None:
        y[first_label:] = 1
    return y


def test_official_reference_values():
    y = _patient(40, 20)
    onset = 26
    base = compute_prediction_utility(y, np.zeros(40, int))

    def gain(t):
        p = np.zeros(40, int); p[t] = 1
        return compute_prediction_utility(y, p) - base

    assert abs(gain(onset - 12) - (0.0 - 0.0)) < 1e-9
    assert abs(gain(onset - 6) - 1.0) < 1e-9
    assert abs(gain(onset) - (1 / 3 + 4 / 3)) < 1e-9
    assert abs(gain(onset + 3) - (0.0 - (-2.0))) < 1e-9
    assert abs(gain(onset - 13) - (-0.05)) < 1e-9
    y0 = _patient(30)
    p = np.zeros(30, int); p[[3, 4, 5]] = 1
    assert abs(compute_prediction_utility(y0, p) - (-0.15)) < 1e-9


def test_vectorised_equals_reference():
    rng = np.random.default_rng(0)
    ys, ps, pids = [], [], []
    for i in range(60):
        n = int(rng.integers(10, 80))
        y = _patient(n, int(rng.integers(0, n)) if rng.random() < 0.4 else None)
        ys.append(y); ps.append((rng.random(n) < 0.3).astype(int)); pids += [f"p{i}"] * n
    y, p = np.concatenate(ys), np.concatenate(ps)
    ctx = UtilityContext.build(np.array(pids), y)
    ref = sum(compute_prediction_utility(a, b) for a, b in zip(ys, ps))
    assert abs(ctx.raw_utility(p) - ref) < 1e-9
    ref0 = sum(compute_prediction_utility(a, np.zeros_like(a)) for a in ys)
    assert abs(ctx.u_inaction - ref0) < 1e-9
    best = []
    for a in ys:
        b = np.zeros_like(a)
        if a.any():
            ts = int(np.argmax(a)) + 6
            b[max(0, ts - 12): min(ts + 3 + 1, len(a))] = 1
        best.append(compute_prediction_utility(a, b))
    assert abs(ctx.u_optimal - sum(best)) < 1e-9


def test_normalisation_bounds():
    y = np.concatenate([_patient(40, 20), _patient(40), _patient(40, 10)])
    pid = np.repeat(["a", "b", "c"], 40)
    ctx = UtilityContext.build(pid, y)
    assert abs(ctx.normalized_utility(np.zeros(120, bool))) < 1e-12
    best = ctx.u_best != ctx.u_neg
    assert ctx.normalized_utility(best) > 0.99
    assert ctx.normalized_utility(np.ones(120, bool)) < ctx.normalized_utility(best)


def test_sweep_matches_direct_evaluation():
    rng = np.random.default_rng(1)
    y = np.concatenate([_patient(50, 25), _patient(50), _patient(50, 15), _patient(50)])
    pid = np.repeat(list("abcd"), 50)
    s = rng.random(200) + 0.5 * y
    ctx = UtilityContext.build(pid, y)
    thr, util = ctx.sweep(s)
    for k in (0, len(thr) // 3, len(thr) - 1):
        assert abs(util[k] - ctx.normalized_utility(s >= thr[k])) < 1e-9
    t_best, u_best = ctx.best_threshold(s)
    assert abs(u_best - ctx.normalized_utility(s >= t_best)) < 1e-9
    assert u_best >= util.max() - 1e-12


def test_published_official_example():
    y=np.array([0,0,0,0,1,1]); p=np.array([0,0,1,1,1,1])
    expected=3.388888888888889
    assert np.isclose(compute_prediction_utility(y,p),expected)
    assert np.isclose(UtilityContext.build(['a']*6,y).raw_utility(p),expected)
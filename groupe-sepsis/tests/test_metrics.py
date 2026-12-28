# importer numpy
import numpy as np

# importer isotoniccalibrator, calibration_metrics depuis sepsis_ews calibration
from sepsis_ews.calibration import IsotonicCalibrator, calibration_metrics
# importer alert_metrics, bootstrap_ci, count_episodes, evaluate, lead_times depuis sepsis_ews metrics
from sepsis_ews.metrics import alert_metrics, bootstrap_ci, count_episodes, evaluate, lead_times
# importer utilitycontext depuis sepsis_ews utility
from sepsis_ews.utility import UtilityContext


# définir _ctx : recevoir les paramètres
def _ctx():
    # patient a : septique, label dès h20 (onset 26) ; b : sain ; c : septique label dès h10 (onset 16)
    y = np.concatenate([np.r_[np.zeros(20), np.ones(20)], np.zeros(40), np.r_[np.zeros(10), np.ones(30)]]).astype(int)
    return UtilityContext.build(np.repeat(list("abc"), 40), y)


# tester lead time and window
def test_lead_time_and_window():
    # définir contexte d’utilité : appeler _ctx avec les paramètres indiqués
    ctx = _ctx()
    p = np.zeros(120, bool)
    p[14] = True                 # patient a : onset 26 -> avance 12 h
    # définir p[80 + 12] : initialiser avec true
    p[80 + 12] = True            # patient c : onset 16 -> avance 4 h
    # définir m : calculer les indicateurs de détection et de charge
    m = alert_metrics(ctx, p)
    # vérifier que sorted(lead_times(ctx, p) tolist()) == [4,0, 12,0]
    assert sorted(lead_times(ctx, p).tolist()) == [4.0, 12.0]
    # vérifier que m['median_lead_time_h'] == 8,0
    assert m["median_lead_time_h"] == 8.0
    # vérifier que m['patient_sensitivity_window'] == 1,0
    assert m["patient_sensitivity_window"] == 1.0
    # vérifier que m['nonseptic_patients_with_alert'] == 0,0
    assert m["nonseptic_patients_with_alert"] == 0.0


# tester episodes cooldown and false alerts
def test_episodes_cooldown_and_false_alerts():
    # définir contexte d’utilité : appeler _ctx avec les paramètres indiqués
    ctx = _ctx()
    # définir p : initialiser un tableau de zéros
    p = np.zeros(120, bool)
    # définir p[[41, 42, 43, 60]] : initialiser avec true
    p[[41, 42, 43, 60]] = True   # patient b (sain) : épisode 1 (41-43) + épisode 2 (60)
    # définir (n, per) : regrouper les alertes en épisodes
    n, per = count_episodes(ctx, p, cooldown_h=6)
    # vérifier que n == 2 and per tolist() == [0, 2, 0]
    assert n == 2 and per.tolist() == [0, 2, 0]
    m = alert_metrics(ctx, p)
    # vérifier que m['nonseptic_patients_with_alert'] == 1,0
    assert m["nonseptic_patients_with_alert"] == 1.0
    # vérifier que m['alert_hours_per_patient_day'] > 0
    assert m["alert_hours_per_patient_day"] > 0


# tester evaluate and bootstrap ranges
def test_evaluate_and_bootstrap_ranges():
    # définir générateur aléatoire : initialiser le générateur pseudo-aléatoire
    rng = np.random.default_rng(0)
    ctx = _ctx()
    # définir s : calculer rng random(120) + 0,8 * ctx labels
    s = rng.random(120) + 0.8 * ctx.labels
    # définir (thr, _) : chercher le seuil maximisant l’utilité
    thr, _ = ctx.best_threshold(s)
    r = evaluate(ctx, s, thr)
    # vérifier que 0,5 < r['auroc'] <= 1 and 0 <= r['auprc'] <= 1
    assert 0.5 < r["auroc"] <= 1 and 0 <= r["auprc"] <= 1
    ci = bootstrap_ci(ctx, s, thr, n_boot=30)
    # parcourir ('auroc', 'auprc', 'utility_normalized') en affectant chaque élément à k
    for k in ("auroc", "auprc", "utility_normalized"):
        # vérifier que ci[k][0] <= ci[k][1]
        assert ci[k][0] <= ci[k][1]


# tester isotonic improves or keeps calibration
def test_isotonic_improves_or_keeps_calibration():
    # définir générateur aléatoire : initialiser le générateur pseudo-aléatoire
    rng = np.random.default_rng(0)
    # définir p_true : calculer rng random(4000) ** 3
    p_true = rng.random(4000) ** 3
    y = (rng.random(4000) < p_true).astype(int)
    raw = np.clip(p_true * 0.3 + 0.0, 0, 1)             # scores mal calibrés (sous-estimés)
    cal = IsotonicCalibrator().fit(raw[:2000], y[:2000]).transform(raw[2000:])
    # vérifier que calibration_metrics(y[2000:], cal)['ece'] < calibration_metrics(y[2000:], raw[2000:])['ece']
    assert calibration_metrics(y[2000:], cal)["ece"] < calibration_metrics(y[2000:], raw[2000:])["ece"]

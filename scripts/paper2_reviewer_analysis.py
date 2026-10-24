"""Paper 2 (CNRIA 2026) — analyse reviewer complete a partir du cache Dirichlet.

Consomme outputs/paper2_reviewer/alphas_{val,test,ood}.npz produits par
scripts/paper2_reviewer_dump.py et produit tous les elements chiffres demandes
par les rapporteurs, sans reentrainement :

  R2/R3 - variabilite inter-seeds (mean +/- std sur les 5 membres)
  R2/R3 - calibration : ECE, MCE, Brier, NLL, diagramme de fiabilite
  R2/R3 - detection OOD : AUROC, AUPR, FPR@95TPR, detection error, test de Mann-Whitney
  R2/R3 - prediction selective : courbe risque-couverture, AURC, E-AURC
  R2    - decomposition aleatoire / epistemique / vacuite
  R2    - confusion derivation V5 vs MLII sur la sonde OOD
  R3    - balanced accuracy, MCC, sensibilite/specificite, IC bootstrap
  R3    - identifiants d'enregistrement par split

Usage:
    python scripts/paper2_reviewer_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.stats import mannwhitneyu
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "outputs/paper2_reviewer"      # alphas_{val,test,ood}.npz (entrees)
OUT = CACHE                                   # repertoire de sortie (voir __main__)
SEEDS = [42, 43, 44, 45, 46]
CLASSES = ["N", "S", "V", "F"]        # classes ID actives (Q est exclue de l'entrainement)
K = 5
EPS = 1e-12
RNG = np.random.default_rng(0)

# Derivation channel-0 lue dans les fichiers .hea de MIT-BIH
V5_RECORDS = {"102", "104", "114"}

# Enregistrements issus d'un meme sujet, etablis a partir des en-tetes .hea :
# 201 et 202 portent le meme quadruplet (age, sexe, identifiants internes)
# "68 M 1960 2851" et l'en-tete de 202 precise "This record was taken from the
# same analog tape as record 201". Le balayage des 48 en-tetes ne revele aucun
# autre doublon (scripts/check_patient_duplicates.py).
SAME_SUBJECT = {"201": "s2851", "202": "s2851"}

# Cote vers lequel on regroupe un sujet a cheval sur validation et test. Le test
# est choisi : le sujet sort ainsi entierement de la selection de modele (T* et
# seuils de deferral sont ajustes sur la validation), direction conservatrice.
REGROUP_TO = "test"


# ─────────────────────────────────────────────────────────────────
#  Quantites d'incertitude
# ─────────────────────────────────────────────────────────────────

def _entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(p * np.log(np.clip(p, EPS, None)), axis=-1)


def expected_dirichlet_entropy(alpha: np.ndarray) -> np.ndarray:
    """E_{pi~Dir(alpha)} H[pi], forme fermee. alpha: (..., K)."""
    alpha = np.clip(alpha, EPS, None)
    s = alpha.sum(-1, keepdims=True)
    return (digamma(s + 1.0) - np.sum((alpha / s) * digamma(alpha + 1.0),
                                      axis=-1, keepdims=True)).squeeze(-1)


def uncertainties(alphas: np.ndarray) -> dict[str, np.ndarray]:
    """alphas: (M, N, K) — M=1 pour un membre unique, M=5 pour l'ensemble.

    Decomposition exacte de l'entropie predictive en trois canaux
    non negatifs (Depeweg et al. 2018 ; Malinin & Gales 2018) :

        H[pbar] = [H[pbar] - E_m H[p^m]]      epistemique (desaccord entre membres)
                + [E_m H[p^m] - E_m E_pi H]   distributionnel (vacuite evidentielle)
                + [E_m E_pi H[pi]]            aleatoire (bruit irreductible)
    """
    alphas = np.clip(np.asarray(alphas, dtype=np.float64), EPS, None)
    s = alphas.sum(-1, keepdims=True)                 # (M, N, 1)
    probs = alphas / s                                # (M, N, K)
    pbar = probs.mean(0)                              # (N, K)

    total = _entropy(pbar)
    mean_H = _entropy(probs).mean(0)
    inner = expected_dirichlet_entropy(alphas).mean(0)

    return {
        "probs": pbar,
        "total_entropy": total,
        "epistemic": np.maximum(total - mean_H, 0.0),
        "distributional": np.maximum(mean_H - inner, 0.0),
        "aleatoric": inner,
        # U = C/S : scalaire EDL classique. Pour l'ensemble on moyenne S entre
        # membres, la moyenne des Dirichlet n'etant pas une Dirichlet.
        "vacuity": (K / s.mean(0)).squeeze(-1),
        "max_prob": pbar.max(-1),
    }


# ─────────────────────────────────────────────────────────────────
#  Metriques discriminatives
# ─────────────────────────────────────────────────────────────────

def clf_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y, pred) * 100,
        "f1_macro": f1_score(y, pred, average="macro", labels=[0, 1, 2, 3],
                             zero_division=0) * 100,
        "f1_weighted": f1_score(y, pred, average="weighted", labels=[0, 1, 2, 3],
                                zero_division=0) * 100,
        "balanced_acc": balanced_accuracy_score(y, pred) * 100,
        "mcc": matthews_corrcoef(y, pred),
    }


def per_class_table(y: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    p, r, f, sup = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2, 3], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3, 4])[:4, :4]
    rows = []
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        rows.append({
            "class": c, "precision": p[i], "recall": r[i], "f1": f[i],
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "support": int(sup[i]),
        })
    return pd.DataFrame(rows)


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, fn, n: int = 1000) -> tuple[float, float]:
    vals = np.empty(n)
    for b in range(n):
        i = RNG.integers(0, len(y), len(y))
        vals[b] = fn(y[i], pred[i])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ─────────────────────────────────────────────────────────────────
#  Calibration
# ─────────────────────────────────────────────────────────────────

def calibration(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    conf = probs.max(-1)
    pred = probs.argmax(-1)
    correct = (pred == y).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = mce = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            bins.append({"bin_lo": lo, "bin_hi": hi, "n": 0,
                         "confidence": np.nan, "accuracy": np.nan})
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        gap = abs(acc_b - conf_b)
        ece += m.mean() * gap
        mce = max(mce, gap)
        bins.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                     "confidence": conf_b, "accuracy": acc_b})

    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, None))))
    return {"ece": ece, "mce": mce, "brier": brier, "nll": nll,
            "bins": pd.DataFrame(bins)}


# ─────────────────────────────────────────────────────────────────
#  Detection OOD
# ─────────────────────────────────────────────────────────────────

def ood_metrics(score_id: np.ndarray, score_ood: np.ndarray) -> dict[str, float]:
    """score eleve = plus probablement OOD. OOD = classe positive."""
    y = np.r_[np.zeros(len(score_id)), np.ones(len(score_ood))]
    s = np.r_[score_id, score_ood]

    auroc = roc_auc_score(y, s)
    aupr_ood = average_precision_score(y, s)
    aupr_id = average_precision_score(1 - y, -s)

    # FPR au seuil qui donne 95 % de TPR sur l'OOD
    thr = np.percentile(score_ood, 5)
    fpr95 = float((score_id >= thr).mean())

    # detection error minimale, priors egaux
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 512)))
    det_err = min(0.5 * (score_ood < t).mean() + 0.5 * (score_id >= t).mean()
                  for t in grid)
    return {"auroc": auroc, "aupr_ood": aupr_ood, "aupr_id": aupr_id,
            "fpr@95tpr": fpr95, "detection_error": float(det_err)}


def cliffs_delta(a: np.ndarray, b: np.ndarray, n: int = 200_000) -> float:
    """Taille d'effet de Cliff, estimee par echantillonnage sur les grands N."""
    ia = RNG.integers(0, len(a), n)
    ib = RNG.integers(0, len(b), n)
    return float(np.mean(np.sign(b[ib] - a[ia])))


# ─────────────────────────────────────────────────────────────────
#  Prediction selective
# ─────────────────────────────────────────────────────────────────

def risk_coverage(score: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """score = incertitude ; on defere les scores les plus eleves en premier."""
    order = np.argsort(score, kind="stable")
    c = correct[order]
    n = len(c)
    cov = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return pd.DataFrame({"coverage": cov, "risk": risk,
                         "accuracy": 1.0 - risk,
                         "threshold": score[order]})


def aurc(rc: pd.DataFrame) -> float:
    return float(np.trapezoid(rc["risk"].to_numpy(), rc["coverage"].to_numpy()))


def optimal_aurc(correct: np.ndarray) -> float:
    """AURC d'un selecteur oracle : meme taux d'erreur, ordre parfait."""
    c = np.sort(correct)[::-1]
    n = len(c)
    risk = 1.0 - np.cumsum(c) / np.arange(1, n + 1)
    return float(np.trapezoid(risk, np.arange(1, n + 1) / n))


# ─────────────────────────────────────────────────────────────────
#  Programme principal
# ─────────────────────────────────────────────────────────────────

def load(split: str):
    d = np.load(CACHE / f"alphas_{split}.npz", allow_pickle=False)
    return d["alphas"], d["labels"], d["records"].astype(str)


def regroup_by_subject(a_val, y_val, r_val, a_test, y_test, r_test):
    """Deplace vers le test les enregistrements d'un sujet a cheval val/test.

    Le split d'origine est disjoint au niveau enregistrement mais pas au niveau
    sujet : 202 alimente la validation et 201 le test alors que les deux
    proviennent du meme patient. Comme aucun des deux n'appartient au train, la
    correction se limite a une re-partition val/test : les checkpoints restent
    valides et aucun reentrainement n'est necessaire.
    """
    assert REGROUP_TO == "test"
    subj_val = {SAME_SUBJECT[r] for r in set(r_val) if r in SAME_SUBJECT}
    subj_test = {SAME_SUBJECT[r] for r in set(r_test) if r in SAME_SUBJECT}
    straddling = subj_val & subj_test
    to_move = sorted(r for r in set(r_val)
                     if SAME_SUBJECT.get(r) in straddling)
    if not to_move:
        return (a_val, y_val, r_val), (a_test, y_test, r_test), {}

    m = np.isin(r_val, to_move)
    a_test = np.concatenate([a_test, a_val[:, m]], axis=1)
    y_test = np.concatenate([y_test, y_val[m]])
    r_test = np.concatenate([r_test, r_val[m]])
    info = {"records": to_move, "subjects": sorted(straddling),
            "n_segments": int(m.sum()), "to": REGROUP_TO}
    return ((a_val[:, ~m], y_val[~m], r_val[~m]),
            (a_test, y_test, r_test), info)


def main(patient_level: bool = True) -> None:
    a_val, y_val, r_val = load("val")
    a_test, y_test, r_test = load("test")
    a_ood, y_ood, r_ood = load("ood")

    report: dict = {}

    # ── 0. separation au niveau sujet (meta-review CNRIA round 2) ─
    moved: dict = {}
    if patient_level:
        (a_val, y_val, r_val), (a_test, y_test, r_test), moved = regroup_by_subject(
            a_val, y_val, r_val, a_test, y_test, r_test)
    groups: dict[str, list[str]] = {}
    for rec, sub in SAME_SUBJECT.items():
        groups.setdefault(sub, []).append(rec)
    report["patient_level_split"] = {
        "enabled": patient_level,
        "known_subjects": {k: sorted(v) for k, v in groups.items()},
        "moved": moved,
        "n_val": int(len(y_val)), "n_test": int(len(y_test)),
        "val_records": sorted(set(r_val.tolist())),
        "test_records": sorted(set(r_test.tolist())),
        "subject_disjoint": bool(
            not ({SAME_SUBJECT[r] for r in set(r_val) if r in SAME_SUBJECT}
                 & {SAME_SUBJECT[r] for r in set(r_test) if r in SAME_SUBJECT})),
    }

    # ── 1. metriques par seed + ensemble ─────────────────────────
    rows, pc_rows = [], []
    for i, seed in enumerate(SEEDS):
        u = uncertainties(a_test[i:i + 1])
        pred = u["probs"].argmax(-1)
        rows.append({"config": f"seed{seed}", **clf_metrics(y_test, pred)})
        t = per_class_table(y_test, pred)
        t.insert(0, "config", f"seed{seed}")
        pc_rows.append(t)

    u_ens = uncertainties(a_test)
    pred_ens = u_ens["probs"].argmax(-1)
    ens_metrics = clf_metrics(y_test, pred_ens)

    df = pd.DataFrame(rows)
    single = df.drop(columns="config")
    summary = pd.concat([
        df,
        pd.DataFrame([{"config": "single mean", **single.mean().to_dict()}]),
        pd.DataFrame([{"config": "single std", **single.std(ddof=1).to_dict()}]),
        pd.DataFrame([{"config": "ensemble x5", **ens_metrics}]),
    ], ignore_index=True)
    summary.to_csv(OUT / "per_seed_metrics.csv", index=False)

    t = per_class_table(y_test, pred_ens)
    t.insert(0, "config", "ensemble x5")
    pc = pd.concat(pc_rows + [t], ignore_index=True)
    agg = (pc[pc.config.str.startswith("seed")]
           .groupby("class")[["precision", "recall", "f1", "sensitivity", "specificity"]]
           .agg(["mean", "std"]))
    pc.to_csv(OUT / "per_class_metrics.csv", index=False)
    agg.to_csv(OUT / "per_class_mean_std.csv")

    # IC bootstrap sur l'ensemble
    report["ensemble_ci95"] = {
        "accuracy": bootstrap_ci(y_test, pred_ens,
                                 lambda a, b: accuracy_score(a, b) * 100),
        "f1_macro": bootstrap_ci(y_test, pred_ens,
                                 lambda a, b: f1_score(a, b, average="macro",
                                                       labels=[0, 1, 2, 3],
                                                       zero_division=0) * 100),
        "balanced_acc": bootstrap_ci(y_test, pred_ens,
                                     lambda a, b: balanced_accuracy_score(a, b) * 100),
    }
    report["trivial_baseline_accuracy"] = float((y_test == 0).mean() * 100)

    # ── 2. calibration ───────────────────────────────────────────
    cal_rows = []
    for i, seed in enumerate(SEEDS):
        c = calibration(uncertainties(a_test[i:i + 1])["probs"], y_test)
        cal_rows.append({"config": f"seed{seed}", **{k: v for k, v in c.items()
                                                     if k != "bins"}})
    c_ens = calibration(u_ens["probs"], y_test)
    cal_rows.append({"config": "ensemble x5",
                     **{k: v for k, v in c_ens.items() if k != "bins"}})
    cal = pd.DataFrame(cal_rows)
    only = cal[cal.config.str.startswith("seed")].drop(columns="config")
    cal = pd.concat([
        cal,
        pd.DataFrame([{"config": "single mean", **only.mean().to_dict()}]),
        pd.DataFrame([{"config": "single std", **only.std(ddof=1).to_dict()}]),
    ], ignore_index=True)
    cal.to_csv(OUT / "calibration.csv", index=False)
    c_ens["bins"].to_csv(OUT / "reliability_ensemble.csv", index=False)
    calibration(uncertainties(a_test[0:1])["probs"], y_test)["bins"].to_csv(
        OUT / "reliability_seed42.csv", index=False)

    # ── 3. detection OOD, tous les scores ────────────────────────
    scores = ["vacuity", "total_entropy", "epistemic", "distributional", "aleatoric"]
    ood_rows = []
    for name, idx in [("seed42", slice(0, 1)), ("ensemble x5", slice(None))]:
        uid = uncertainties(a_test[idx])
        uod = uncertainties(a_ood[idx])
        for s in scores:
            if s == "epistemic" and name == "seed42":
                continue                      # identiquement nul avec un seul membre
            ood_rows.append({"config": name, "score": s,
                             **ood_metrics(uid[s], uod[s]),
                             "mean_id": float(uid[s].mean()),
                             "mean_ood": float(uod[s].mean()),
                             "delta": float(uod[s].mean() - uid[s].mean())})
        ood_rows.append({"config": name, "score": "1 - max_prob",
                         **ood_metrics(1 - uid["max_prob"], 1 - uod["max_prob"]),
                         "mean_id": float(1 - uid["max_prob"].mean()),
                         "mean_ood": float(1 - uod["max_prob"].mean()),
                         "delta": float(uid["max_prob"].mean() - uod["max_prob"].mean())})
    pd.DataFrame(ood_rows).to_csv(OUT / "ood_detection.csv", index=False)

    # test statistique sur le score U du modele unique (celui de l'article)
    u_id42 = uncertainties(a_test[0:1])["vacuity"]
    u_od42 = uncertainties(a_ood[0:1])["vacuity"]
    stat, p = mannwhitneyu(u_od42, u_id42, alternative="greater")
    boot = [float(RNG.choice(u_od42, len(u_od42)).mean()
                  - RNG.choice(u_id42, len(u_id42)).mean()) for _ in range(2000)]
    report["delta_U_seed42"] = {
        "U_id": float(u_id42.mean()), "U_id_std": float(u_id42.std()),
        "U_ood": float(u_od42.mean()), "U_ood_std": float(u_od42.std()),
        "delta": float(u_od42.mean() - u_id42.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "mannwhitney_U": float(stat), "p_value": float(p),
        "cliffs_delta": cliffs_delta(u_id42, u_od42),
    }

    # ── 4. confusion derivation / enregistrement sur la sonde OOD ─
    train_recs = set(pd.read_csv(ROOT / "data/mitdb/train_manifest.csv")["signal_path"]
                     .str.extract(r"(\d+)_", expand=False))
    rec_rows = []
    for rec in sorted(set(r_ood)):
        m = r_ood == rec
        rec_rows.append({"record": rec, "n": int(m.sum()),
                         "lead_ch0": "V5" if rec in V5_RECORDS else "MLII",
                         "in_train": rec in train_recs,
                         "mean_U": float(u_od42[m].mean())})
    report["ood_beats_from_train_records"] = int(
        sum(r["n"] for r in rec_rows if r["in_train"]))
    pd.DataFrame(rec_rows).to_csv(OUT / "ood_by_record.csv", index=False)

    id_v5 = np.isin(r_test, list(V5_RECORDS))
    ood_v5 = np.isin(r_ood, list(V5_RECORDS))
    u_id_ens = u_ens["vacuity"]
    u_od_ens = uncertainties(a_ood)["vacuity"]
    group_rows = []
    for cfg, ui, uo in [("seed42", u_id42, u_od42),
                        ("ensemble x5", u_id_ens, u_od_ens)]:
        for tag, mi, mo in [
            ("all", np.ones_like(id_v5, bool), np.ones_like(ood_v5, bool)),
            ("MLII only", ~id_v5, ~ood_v5),
            ("V5 only", id_v5, ood_v5),
            ("OOD records unseen in train", np.ones_like(id_v5, bool),
             ~np.isin(r_ood, list(train_recs))),
        ]:
            if mo.sum() == 0 or mi.sum() == 0:
                continue
            group_rows.append({"config": cfg, "subset": tag,
                               "n_id": int(mi.sum()), "n_ood": int(mo.sum()),
                               "U_id": float(ui[mi].mean()),
                               "U_ood": float(uo[mo].mean()),
                               "delta": float(uo[mo].mean() - ui[mi].mean()),
                               **ood_metrics(ui[mi], uo[mo])})
    pd.DataFrame(group_rows).to_csv(OUT / "ood_lead_confound.csv", index=False)

    # ── 5. risque-couverture, seuil choisi sur la validation ─────
    u_val = uncertainties(a_val)["vacuity"]
    for tag, unc, correct in [
        ("ensemble_id", u_ens["vacuity"], (pred_ens == y_test).astype(float)),
        ("seed42_id", u_id42, (uncertainties(a_test[0:1])["probs"].argmax(-1)
                               == y_test).astype(float)),
    ]:
        rc = risk_coverage(unc, correct)
        rc.iloc[:: max(1, len(rc) // 500)].to_csv(OUT / f"risk_coverage_{tag}.csv",
                                                  index=False)
        report[f"aurc_{tag}"] = aurc(rc)
        report[f"eaurc_{tag}"] = aurc(rc) - optimal_aurc(correct)
        report[f"accuracy_at_coverage_{tag}"] = {
            str(cv): float(rc.loc[(rc.coverage - cv).abs().idxmin(), "accuracy"])
            for cv in (1.0, 0.95, 0.90, 0.80, 0.70, 0.50)
        }

    # seuil de deferement calibre sur la validation, applique au test + OOD
    u_ens_ood = uncertainties(a_ood)["vacuity"]
    thr_rows = []
    for q in (0.80, 0.90, 0.95):
        thr = float(np.quantile(u_val, q))
        keep = u_ens["vacuity"] <= thr
        thr_rows.append({
            "val_quantile": q, "threshold": thr,
            "id_coverage": float(keep.mean()),
            "id_accuracy_kept": float((pred_ens[keep] == y_test[keep]).mean()),
            "ood_deferred": float((u_ens_ood > thr).mean()),
        })
    pd.DataFrame(thr_rows).to_csv(OUT / "deferral_thresholds.csv", index=False)

    # ── 6. decomposition ID vs OOD ───────────────────────────────
    dec_rows = []
    for name, idx in [("seed42", slice(0, 1)), ("ensemble x5", slice(None))]:
        uid, uod = uncertainties(a_test[idx]), uncertainties(a_ood[idx])
        for comp in ["total_entropy", "aleatoric", "distributional", "epistemic",
                     "vacuity"]:
            dec_rows.append({"config": name, "component": comp,
                             "id_mean": float(uid[comp].mean()),
                             "id_std": float(uid[comp].std()),
                             "ood_mean": float(uod[comp].mean()),
                             "ood_std": float(uod[comp].std()),
                             "delta": float(uod[comp].mean() - uid[comp].mean())})
    pd.DataFrame(dec_rows).to_csv(OUT / "decomposition.csv", index=False)

    # ── 6bis. recalibration post-hoc de l'evidence ───────────────
    # Le plafond d'evidence (cap=20, K=5) borne la confiance a
    # (cap+1)/(cap+K-1) = 0.84 : le modele est sous-confiant par construction.
    # On teste cette explication en ajustant un unique scalaire T sur la
    # validation, alpha' = 1 + (alpha - 1)/T, sans retoucher aux poids.
    def rescale(alphas: np.ndarray, T: float) -> np.ndarray:
        return 1.0 + (np.clip(alphas, 1.0, None) - 1.0) / T

    def nll_of(alphas: np.ndarray, y: np.ndarray, T: float) -> float:
        a = rescale(alphas, T)
        pr = (a / a.sum(-1, keepdims=True)).mean(0)
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(y)), y], EPS, None))))

    grid = np.exp(np.linspace(np.log(0.02), np.log(5.0), 200))
    T_star = float(min(grid, key=lambda t: nll_of(a_val.astype(np.float64), y_val, t)))
    cal_before = calibration(u_ens["probs"], y_test)
    a_cal = rescale(a_test.astype(np.float64), T_star)
    p_cal = (a_cal / a_cal.sum(-1, keepdims=True)).mean(0)
    cal_after = calibration(p_cal, y_test)
    report["evidence_rescaling"] = {
        "T_star_on_val": T_star,
        # S >= (cap+1) + (K-1) quand une seule classe sature le plafond
        "confidence_ceiling_capped": (20 + 1) / (20 + K),
        "frac_test_at_evidence_cap": float((a_test[0].max(-1) >= 20.9).mean()),
        "mean_confidence_before": float(u_ens["probs"].max(-1).mean()),
        "mean_confidence_after": float(p_cal.max(-1).mean()),
        # le rescaling precede la moyenne d'ensemble : il peut donc deplacer
        # quelques argmax, contrairement au cas d'un membre unique
        "argmax_changed_frac": float((p_cal.argmax(-1) != pred_ens).mean()),
        "accuracy_after": float((p_cal.argmax(-1) == y_test).mean() * 100),
        "f1_macro_after": float(f1_score(y_test, p_cal.argmax(-1), average="macro",
                                         labels=[0, 1, 2, 3], zero_division=0) * 100),
        "before": {k: v for k, v in cal_before.items() if k != "bins"},
        "after": {k: v for k, v in cal_after.items() if k != "bins"},
    }
    cal_after["bins"].to_csv(OUT / "reliability_ensemble_rescaled.csv", index=False)

    # ── 7. champ receptif effectif ───────────────────────────────
    # 6 blocs Inception, plus grand noyau 40, stride 1 : RF = 1 + 6*(40-1)
    rf = 1 + 6 * (40 - 1)
    report["receptive_field"] = {"samples": rf, "ms": round(rf / 360 * 1000, 1)}
    report["kernel_ms"] = {k: round(k / 360 * 1000, 1) for k in (10, 20, 40)}

    # ── 8. composition des splits ────────────────────────────────
    splits = []
    for tag, recs, ys in [("val", r_val, y_val), ("test", r_test, y_test),
                          ("ood", r_ood, y_ood)]:
        for rec in sorted(set(recs)):
            m = recs == rec
            splits.append({"split": tag, "record": rec, "n": int(m.sum()),
                           "lead_ch0": "V5" if rec in V5_RECORDS else "MLII"})
    pd.DataFrame(splits).to_csv(OUT / "split_records.csv", index=False)

    report["class4_ever_predicted"] = bool((pred_ens == 4).any())

    (OUT / "reviewer_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("\n[ok] CSV écrits dans", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Analyse reviewer Paper 2 a partir du cache Dirichlet.")
    ap.add_argument("--split", choices=["patient", "record"], default="patient",
                    help="patient : 201/202 regroupes cote test (defaut, round 2) ; "
                         "record : split d'origine du round 1")
    ap.add_argument("--out", type=Path, default=None,
                    help="repertoire de sortie (defaut : depend de --split)")
    args = ap.parse_args()

    OUT = args.out or (ROOT / "outputs/paper2_reviewer_patient"
                       if args.split == "patient" else CACHE)
    OUT.mkdir(parents=True, exist_ok=True)
    main(patient_level=args.split == "patient")

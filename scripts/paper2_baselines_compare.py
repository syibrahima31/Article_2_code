"""Paper 2 (CNRIA 2026) — comparaison controlee EDL vs softmax vs MC-Dropout.

Repond a la puce 2 du meta-relecteur du round 2 : « add controlled baselines
using the same InceptionTime backbone, including a conventional softmax model
and appropriate calibration/uncertainty alternatives. The current evidence does
not establish that the evidential formulation is preferable, particularly
because MSP/entropy outperform vacuity for the reported single model. »

Les trois methodes partagent backbone, split, recette d'optimisation et seeds ;
seule la tete change. Tout est recalcule depuis les caches de predictions, sans
reentrainement :

  EDL         outputs/paper2_reviewer/alphas_{val,test,ood}.npz
  softmax     outputs/paper2_baselines/softmax/probs_{...}.npz
  mc_dropout  outputs/paper2_baselines/mc_dropout/probs_{...}.npz

Le regroupement au niveau sujet (201/202, cf. puce 1) est applique a l'identique
aux trois methodes : sans cela la comparaison porterait sur des jeux de test
differents.

Usage:
    python scripts/paper2_baselines_compare.py
    python scripts/paper2_baselines_compare.py --split record   # split du round 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.paper2_reviewer_analysis import (  # noqa: E402
    CACHE, SAME_SUBJECT, aurc, calibration, clf_metrics, ood_metrics,
    optimal_aurc, risk_coverage, uncertainties,
)

BASE = ROOT / "outputs/paper2_baselines"
OUT = ROOT / "outputs/paper2_baselines/comparison"
SEEDS = [42, 43, 44, 45, 46]
EPS = 1e-12


# ─────────────────────────────────────────────────────────────────
#  Chargement + regroupement par sujet, commun aux trois methodes
# ─────────────────────────────────────────────────────────────────

def move_mask(r_val: np.ndarray, r_test: np.ndarray) -> np.ndarray:
    """Masque des segments de validation a deplacer vers le test.

    Meme regle que scripts/paper2_reviewer_analysis.regroup_by_subject : un
    sujet present des deux cotes est regroupe cote test.
    """
    subj_val = {SAME_SUBJECT[r] for r in set(r_val) if r in SAME_SUBJECT}
    subj_test = {SAME_SUBJECT[r] for r in set(r_test) if r in SAME_SUBJECT}
    straddling = subj_val & subj_test
    to_move = sorted(r for r in set(r_val) if SAME_SUBJECT.get(r) in straddling)
    return np.isin(r_val, to_move)


def _cat(val_arr: np.ndarray, test_arr: np.ndarray, m: np.ndarray):
    """Deplace les elements masques de val vers test, le long de l'axe 1."""
    return (np.concatenate([test_arr, val_arr[:, m]], axis=1),
            val_arr[:, ~m])


def load_edl(patient: bool) -> dict:
    d = {s: np.load(CACHE / f"alphas_{s}.npz") for s in ("val", "test", "ood")}
    a_val, a_test = d["val"]["alphas"], d["test"]["alphas"]
    y_val, y_test = d["val"]["labels"], d["test"]["labels"]
    r_val = d["val"]["records"].astype(str)
    r_test = d["test"]["records"].astype(str)

    if patient:
        m = move_mask(r_val, r_test)
        a_test, a_val = _cat(a_val, a_test, m)
        y_test = np.concatenate([y_test, y_val[m]]); y_val = y_val[~m]
        r_test = np.concatenate([r_test, r_val[m]]); r_val = r_val[~m]

    return {"kind": "edl", "a_test": a_test, "a_ood": d["ood"]["alphas"],
            "y_test": y_test, "r_test": r_test,
            "a_val": a_val, "y_val": y_val}


def load_baseline(name: str, patient: bool) -> dict | None:
    run = BASE / name
    if not all((run / f"probs_{s}.npz").exists() for s in ("val", "test", "ood")):
        return None
    d = {s: np.load(run / f"probs_{s}.npz") for s in ("val", "test", "ood")}

    p_val, p_test = d["val"]["probs"], d["test"]["probs"]
    e_val, e_test = d["val"]["expected_entropy"], d["test"]["expected_entropy"]
    l_val, l_test = d["val"]["logits"], d["test"]["logits"]
    y_val, y_test = d["val"]["labels"], d["test"]["labels"]
    r_val = d["val"]["records"].astype(str)
    r_test = d["test"]["records"].astype(str)

    if patient:
        m = move_mask(r_val, r_test)
        p_test, p_val = _cat(p_val, p_test, m)
        l_test, l_val = _cat(l_val, l_test, m)
        e_test = np.concatenate([e_test, e_val[:, m]], axis=1); e_val = e_val[:, ~m]
        y_test = np.concatenate([y_test, y_val[m]]); y_val = y_val[~m]
        r_test = np.concatenate([r_test, r_val[m]]); r_val = r_val[~m]

    return {"kind": name,
            "p_test": p_test, "e_test": e_test, "l_test": l_test,
            "p_ood": d["ood"]["probs"], "e_ood": d["ood"]["expected_entropy"],
            "l_ood": d["ood"]["logits"],
            "y_test": y_test, "r_test": r_test,
            "mc_passes": int(d["test"]["mc_passes"])}


# ─────────────────────────────────────────────────────────────────
#  Scores d'incertitude, une entree par methode
# ─────────────────────────────────────────────────────────────────

def _entropy(p: np.ndarray) -> np.ndarray:
    return -np.sum(p * np.log(np.clip(p, EPS, None)), axis=-1)


def edl_scores(alphas: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    u = uncertainties(alphas)
    return u["probs"], {
        "vacuity (U = K/S)": u["vacuity"],
        "predictive entropy": u["total_entropy"],
        "1 - max prob (MSP)": 1.0 - u["max_prob"],
    }


def softmax_scores(probs: np.ndarray, exp_ent: np.ndarray, logits: np.ndarray,
                   passes: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """probs/exp_ent/logits : (M, N, .). M=1 pour un membre, 5 pour l'ensemble.

    `passes` vaut 1 pour le softmax deterministe : l'information mutuelle y est
    nulle par construction et n'est pas reportee (la lire depuis le nombre de
    passes evite de dependre d'un seuil numerique sur du float32).
    """
    pbar = probs.mean(0)
    total = _entropy(pbar)
    scores = {
        "1 - max prob (MSP)": 1.0 - pbar.max(-1),
        "predictive entropy": total,
        # energie : -logsumexp(logits), moyennee sur les membres
        "energy": -np.mean(
            np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1))
            + logits.max(-1), axis=0),
    }
    if passes > 1:
        # information mutuelle = desaccord entre passes stochastiques
        scores["mutual information"] = total - exp_ent.mean(0)
    return pbar, scores


def method_scores(m: dict, idx: slice) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """Retourne (probs_test, scores_test, probs_ood, scores_ood)."""
    if m["kind"] == "edl":
        p_id, s_id = edl_scores(m["a_test"][idx])
        p_od, s_od = edl_scores(m["a_ood"][idx])
    else:
        p_id, s_id = softmax_scores(m["p_test"][idx], m["e_test"][idx],
                                    m["l_test"][idx], m["mc_passes"])
        p_od, s_od = softmax_scores(m["p_ood"][idx], m["e_ood"][idx],
                                    m["l_ood"][idx], m["mc_passes"])
    return p_id, s_id, p_od, s_od


# ─────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["patient", "record"], default="patient")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    patient = args.split == "patient"
    out = args.out or OUT
    out.mkdir(parents=True, exist_ok=True)

    methods = {"EDL (article)": load_edl(patient)}
    for name, label in [("softmax", "Softmax + CE"),
                        ("mc_dropout", "MC-Dropout")]:
        m = load_baseline(name, patient)
        if m is None:
            print(f"[attente] {name} : predictions absentes "
                  f"({BASE / name}/probs_*.npz) — baseline ignoree", flush=True)
            continue
        methods[label] = m

    if len(methods) == 1:
        print("\n[!] Seul l'EDL est disponible. Lancer d'abord l'entrainement des\n"
              "    baselines (notebooks/colab_paper2_baselines.ipynb) puis\n"
              "    scripts/paper2_baselines_dump.py.", flush=True)

    clf_rows, ood_rows, sel_rows = [], [], []

    for label, m in methods.items():
        y = m["y_test"]

        # ── classification : par seed, puis moyenne/ecart-type, puis ensemble
        per_seed = []
        for i in range(len(SEEDS)):
            p_id, _, _, _ = method_scores(m, slice(i, i + 1))
            per_seed.append(clf_metrics(y, p_id.argmax(-1)))
        d = pd.DataFrame(per_seed)
        p_ens, s_id, p_ood_ens, s_od = method_scores(m, slice(None))
        ens = clf_metrics(y, p_ens.argmax(-1))

        clf_rows.append({"method": label, "config": "single mean",
                         **d.mean().to_dict()})
        clf_rows.append({"method": label, "config": "single std",
                         **d.std(ddof=1).to_dict()})
        clf_rows.append({"method": label, "config": "ensemble x5", **ens})

        # ── calibration de l'ensemble
        cal = calibration(p_ens, y)
        clf_rows[-1].update({k: v for k, v in cal.items() if k != "bins"})

        # ── detection OOD : chaque score de la methode
        for cfg, idx in [("seed42", slice(0, 1)), ("ensemble x5", slice(None))]:
            _, sid, _, sod = method_scores(m, idx)
            for name in sid:
                if name not in sod:
                    continue
                ood_rows.append({"method": label, "config": cfg, "score": name,
                                 **ood_metrics(sid[name], sod[name]),
                                 "mean_id": float(sid[name].mean()),
                                 "mean_ood": float(sod[name].mean()),
                                 "delta": float(sod[name].mean()
                                                - sid[name].mean())})

        # ── prediction selective sur l'ID, score principal de chaque methode
        primary = ("vacuity (U = K/S)" if m["kind"] == "edl"
                   else "1 - max prob (MSP)")
        correct = (p_ens.argmax(-1) == y)
        rc = risk_coverage(s_id[primary], correct)
        sel_rows.append({"method": label, "score": primary,
                         "aurc": aurc(rc),
                         "eaurc": aurc(rc) - optimal_aurc(correct),
                         "acc@100%": float(correct.mean() * 100),
                         "acc@90%": float(
                             rc.iloc[(rc["coverage"] - 0.9).abs().argmin()]["accuracy"]
                             * 100)})

    clf = pd.DataFrame(clf_rows)
    ood = pd.DataFrame(ood_rows)
    sel = pd.DataFrame(sel_rows)
    clf.to_csv(out / "classification.csv", index=False)
    ood.to_csv(out / "ood_detection.csv", index=False)
    sel.to_csv(out / "selective_prediction.csv", index=False)

    # ── verdict sur la question du meta-relecteur ─────────────────
    verdict = {}
    for label in methods:
        sub = ood[(ood.method == label) & (ood.config == "seed42")]
        if len(sub):
            best = sub.loc[sub.auroc.idxmax()]
            verdict[label] = {"best_score": best["score"],
                              "auroc": float(best.auroc)}
    edl_sub = ood[(ood.method == "EDL (article)") & (ood.config == "seed42")]
    if len(edl_sub):
        vac = edl_sub[edl_sub.score == "vacuity (U = K/S)"]
        if len(vac):
            verdict["vacuity_auroc_seed42"] = float(vac.auroc.iloc[0])
            verdict["vacuity_is_best_within_edl"] = bool(
                vac.auroc.iloc[0] >= edl_sub.auroc.max() - 1e-9)

    report = {"split": args.split,
              "methods": sorted(methods),
              "n_test": int(len(next(iter(methods.values()))["y_test"])),
              "best_ood_score_per_method": verdict}
    (out / "comparison_report.json").write_text(json.dumps(report, indent=2))

    # ── affichage ────────────────────────────────────────────────
    pd.set_option("display.width", 200)
    print(f"\n=== split : {args.split} | n_test = {report['n_test']} ===")
    print("\n--- classification ---")
    print(clf[["method", "config", "accuracy", "f1_macro", "balanced_acc"]]
          .to_string(index=False))
    print("\n--- detection OOD (modele unique, seed 42) ---")
    sub = ood[ood.config == "seed42"]
    if len(sub):
        print(sub[["method", "score", "auroc", "detection_error", "delta"]]
              .to_string(index=False))
    print("\n--- prediction selective (ensemble) ---")
    print(sel.to_string(index=False))
    print(f"\n[ok] ecrit dans {out}")


if __name__ == "__main__":
    main()

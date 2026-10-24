"""Article 7 — group-conditional conformal coverage protocol on MIT-BIH.

Four experiments, all run on CPU from the cached predictive distributions of
``outputs/article7/probs_*.npz`` (19 held-out patients, none seen in training):

  A  Diagnostic on the official calibration/test split: marginal coverage vs
     per-patient, per-class and per-group coverage.
  B  Exchangeability audit: distribution of coverage over repeated splits, when
     the split is drawn over segments (patients shared) vs over patients.
  C  Conditioning comparison: marginal / group-Mondrian / class-Mondrian /
     (group x class)-Mondrian, on repeated patient-disjoint stratified splits.
  D  Sample-size law: coverage error as a function of the number of calibration
     *patients*, at matched segment counts, plus the clustering design effect.

Prediction sets follow the textbook split-conformal definition
``C(x) = {c : s(x, c) <= q_hat(taxonomy)}``, the top-1 class being kept when the
set would otherwise be empty; the taxonomy is what distinguishes the four
methods.

Usage: python scripts/run_group_conformal.py [--draws 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.uq import group_conformal as gc  # noqa: E402

OUT = ROOT / "outputs" / "article7"
SEEDS = [42, 43, 44, 45, 46]
HEADS = ["edl", "softmax"]
ALPHAS = [0.10, 0.05]
K_REG, LAM, K = 1, 0.01, 5
CLASS_NAMES = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}
MIN_CELL = 20            # smallest test cell we are willing to report a rate on

SCHEMES = {"sex": "sex", "age": "age_band", "therapy": "therapy_burden",
           "glycoside": "cardiac_glycoside"}


# ──────────────────────────────────────────────────────────────────
#  data
# ──────────────────────────────────────────────────────────────────

def load(head: str, seed: int, groups: pd.DataFrame) -> dict:
    d = np.load(OUT / f"probs_{head}_seed{seed}.npz", allow_pickle=True)
    split = d["split"].astype(str)
    idm = split != "ood"
    probs = d["probs"][idm].astype(np.float64)
    rng = np.random.default_rng(10_000 + seed)
    S = gc.class_scores(probs, rng, K_REG, LAM)
    S_ood = gc.class_scores(d["probs"][~idm].astype(np.float64), rng, K_REG, LAM)
    rec = d["record"].astype(str)[idm]
    gmap = {n: groups.set_index("record")[c].astype(str).to_dict() for n, c in SCHEMES.items()}
    return dict(S=S, y=d["labels"][idm], rec=rec, S_ood=S_ood, probs=probs,
                grp={n: np.array([gmap[n][r] for r in rec]) for n in SCHEMES},
                cal_official=np.isin(rec, groups.loc[groups.splits.str.startswith("val"),
                                                     "record"].to_numpy()))


def metrics(S_t, y_t, q_row, rec_t, g_t) -> dict:
    """Coverage / efficiency of one calibrated configuration on one test set."""
    member = gc.sets_from_class_scores(S_t, q_row)
    sizes = member.sum(1)
    hit = member[np.arange(len(y_t)), y_t]
    empty = ~(S_t <= np.asarray(q_row, dtype=np.float64)).any(axis=1)

    def worst(keys):
        vals = [(k, float(hit[m].mean()), int(m.sum()))
                for k in np.unique(keys) for m in [keys == k] if m.sum() >= MIN_CELL]
        return min(vals, key=lambda t: t[1]) if vals else (None, np.nan, 0)

    cell = np.array([f"{g}|{c}" for g, c in zip(g_t, y_t)])
    wc_lbl, wc_cov, wc_n = worst(y_t)
    wp_lbl, wp_cov, wp_n = worst(rec_t)
    wg_lbl, wg_cov, wg_n = worst(g_t)
    wx_lbl, wx_cov, wx_n = worst(cell)
    return dict(coverage=float(hit.mean()), set_size=float(sizes.mean()),
                defer=float((sizes >= 2).mean()), empty_rate=float(empty.mean()),
                worst_class=wc_lbl, worst_class_cov=wc_cov,
                worst_patient=wp_lbl, worst_patient_cov=wp_cov,
                worst_group=wg_lbl, worst_group_cov=wg_cov,
                worst_cell=wx_lbl, worst_cell_cov=wx_cov)


def thresholds(method, S_c, y_c, g_c, alpha, levels, g_t, n_t):
    """Per-row (n_t, K) threshold matrix for one taxonomy, with fallbacks."""
    q_marg = gc.conformal_quantile(S_c[np.arange(len(y_c)), y_c], alpha)
    undef = 0
    if method == "marginal":
        Q = np.full((n_t, K), q_marg)
    elif method == "group":
        thr = gc.mondrian_thresholds(S_c[np.arange(len(y_c)), y_c], g_c, alpha, levels)
        undef = sum(not np.isfinite(v) for v in thr.values())
        Q = np.repeat(gc.apply_thresholds(g_t, thr, q_marg)[:, None], K, axis=1)
    elif method == "class":
        qc = gc.class_thresholds(S_c, y_c, alpha, K)
        undef = int(np.sum(~np.isfinite(qc)))
        qc = np.where(np.isfinite(qc), qc, q_marg)
        Q = np.repeat(qc[None, :], n_t, axis=0)
    else:                                     # group x class
        cross = gc.cross_thresholds(S_c, y_c, g_c, alpha, K, levels)
        qc = gc.class_thresholds(S_c, y_c, alpha, K)
        undef = int(sum(np.sum(~np.isfinite(v)) for v in cross.values()))
        Q = np.empty((n_t, K))
        for g in levels:
            m = g_t == g
            if not m.any():
                continue
            row = np.where(np.isfinite(cross[g]), cross[g],
                           np.where(np.isfinite(qc), qc, q_marg))
            Q[m] = row
    return Q, q_marg, undef


# ──────────────────────────────────────────────────────────────────
#  experiments
# ──────────────────────────────────────────────────────────────────

def exp_A(data, groups) -> pd.DataFrame:
    rows = []
    for (head, seed), D in data.items():
        cal = D["cal_official"]
        tst = ~cal
        S_c, y_c = D["S"][cal], D["y"][cal]
        S_t, y_t, rec_t = D["S"][tst], D["y"][tst], D["rec"][tst]
        for alpha in ALPHAS:
            for scheme, gv in D["grp"].items():
                g_c, g_t = gv[cal], gv[tst]
                levels = sorted(np.unique(gv).tolist())
                for method in ["marginal", "group", "class", "group_class"]:
                    Q, q_marg, undef = thresholds(method, S_c, y_c, g_c, alpha,
                                                  levels, g_t, tst.sum())
                    m = metrics(S_t, y_t, Q, rec_t, g_t)
                    ood = gc.sets_from_class_scores(D["S_ood"], Q[:1].repeat(len(D["S_ood"]), 0)
                                                    if method != "group_class" else
                                                    np.repeat(Q.mean(0)[None, :], len(D["S_ood"]), 0))
                    m.update(head=head, seed=seed, alpha=alpha, scheme=scheme,
                             method=method, undefined_cells=undef,
                             defer_ood=float((ood.sum(1) >= 2).mean()))
                    # per-cell detail, kept for the tables
                    det = {}
                    for g in levels:
                        mg = g_t == g
                        if mg.sum() < MIN_CELL:
                            continue
                        memb = gc.sets_from_class_scores(S_t[mg], Q[mg])
                        hit = memb[np.arange(mg.sum()), y_t[mg]]
                        det[g] = dict(n=int(mg.sum()),
                                      n_pat=int(len(np.unique(rec_t[mg]))),
                                      cov=float(hit.mean()),
                                      size=float(memb.sum(1).mean()),
                                      defer=float((memb.sum(1) >= 2).mean()))
                    m["per_group"] = json.dumps(det)
                    memb = gc.sets_from_class_scores(S_t, Q)
                    hit = memb[np.arange(len(y_t)), y_t]
                    m["per_class"] = json.dumps({
                        CLASS_NAMES[c]: dict(n=int((y_t == c).sum()),
                                             cov=float(hit[y_t == c].mean()) if (y_t == c).any() else None)
                        for c in range(K)})
                    m["per_patient"] = json.dumps({
                        r: dict(n=int((rec_t == r).sum()),
                                cov=float(hit[rec_t == r].mean()),
                                size=float(memb[rec_t == r].sum(1).mean()),
                                defer=float((memb[rec_t == r].sum(1) >= 2).mean()))
                        for r in np.unique(rec_t)})
                    rows.append(m)
    return pd.DataFrame(rows)


def exp_B(data, draws) -> pd.DataFrame:
    rows = []
    for (head, seed), D in data.items():
        for alpha in ALPHAS:
            for regime in ["segment", "patient"]:
                rng = np.random.default_rng(zlib.crc32(f"B|{head}|{seed}|{alpha}|{regime}".encode()))
                for b in range(draws):
                    cal, tst = (gc.split_by_segment(len(D["y"]), rng) if regime == "segment"
                                else gc.split_by_patient(D["rec"], rng))
                    S_c, y_c = D["S"][cal], D["y"][cal]
                    Q, q_marg, _ = thresholds("marginal", S_c, y_c, None, alpha, None,
                                              None, int(tst.sum()))
                    m = metrics(D["S"][tst], D["y"][tst], Q, D["rec"][tst],
                                D["grp"]["therapy"][tst])
                    m.update(head=head, seed=seed, alpha=alpha, regime=regime, draw=b,
                             q=q_marg, n_cal_pat=int(len(np.unique(D["rec"][cal]))))
                    rows.append(m)
    return pd.DataFrame(rows)


def exp_C(data, draws) -> pd.DataFrame:
    rows = []
    for (head, seed), D in data.items():
        for alpha in ALPHAS:
            for scheme, gv in D["grp"].items():
                levels = sorted(np.unique(gv).tolist())
                rng = np.random.default_rng(zlib.crc32(f"C|{head}|{seed}|{alpha}|{scheme}".encode()))
                for b in range(draws):
                    cal, tst = gc.split_by_patient(D["rec"], rng, stratify=gv, min_per_group=1)
                    S_c, y_c, g_c = D["S"][cal], D["y"][cal], gv[cal]
                    S_t, y_t, g_t, rec_t = D["S"][tst], D["y"][tst], gv[tst], D["rec"][tst]
                    for method in ["marginal", "group", "class", "group_class"]:
                        Q, _, undef = thresholds(method, S_c, y_c, g_c, alpha, levels,
                                                 g_t, int(tst.sum()))
                        m = metrics(S_t, y_t, Q, rec_t, g_t)
                        m.update(head=head, seed=seed, alpha=alpha, scheme=scheme,
                                 method=method, draw=b, undefined_cells=undef,
                                 n_cal_pat=int(len(np.unique(D["rec"][cal]))))
                        rows.append(m)
    return pd.DataFrame(rows)


def _matched_beats(S_pool, y_pool, per_class_n, rng):
    """Same per-class beat budget, drawn across every patient of the pool."""
    idx = []
    for c in range(K):
        avail = np.flatnonzero(y_pool == c)
        take = min(int(per_class_n[c]), len(avail))
        if take:
            idx.append(rng.choice(avail, size=take, replace=False))
    idx = np.concatenate(idx) if idx else np.array([0])
    return S_pool[idx], y_pool[idx]


def exp_D(data, draws) -> pd.DataFrame:
    """Sample-size law on a *fixed* evaluation set.

    Nine patients are reserved once and for all for evaluation, so that the only
    quantity that varies is the calibration draw; ``m`` calibration patients are
    then drawn from the ten remaining ones. The matched-beat control draws the
    same per-class beat budget from the whole calibration pool, i.e. the same
    number of beats spread over ten patients: the gap between the two curves is
    the price of having few *patients* rather than few beats.
    """
    rows = []
    for (head, seed), D in data.items():
        pats = np.unique(D["rec"])
        eval_pat = set(pats[::2][:9].tolist())          # fixed, deterministic
        ev = np.isin(D["rec"], list(eval_pat))
        S_e, y_e, rec_e = D["S"][ev], D["y"][ev], D["rec"][ev]
        g_e = D["grp"]["therapy"][ev]
        n_e = int(ev.sum())
        S_p, y_p, rec_p = D["S"][~ev], D["y"][~ev], D["rec"][~ev]
        pool = np.unique(rec_p)

        for alpha in ALPHAS:
            floor = gc.min_calibration_size(alpha)
            rng = np.random.default_rng(zlib.crc32(f"D|{head}|{seed}|{alpha}".encode()))
            for m_pat in range(1, len(pool) + 1):
                for b in range(draws):
                    cal_pat = rng.choice(pool, size=m_pat, replace=False)
                    cal = np.isin(rec_p, cal_pat)
                    per_class_n = np.bincount(y_p[cal], minlength=K)
                    variants = {"patients": (S_p[cal], y_p[cal]),
                                "matched_beats": _matched_beats(S_p, y_p, per_class_n, rng)}
                    for control, (Sc_, yc_) in variants.items():
                        q_marg = gc.conformal_quantile(Sc_[np.arange(len(yc_)), yc_], alpha)
                        qc = gc.class_thresholds(Sc_, yc_, alpha, K)
                        undef = int(np.sum(~np.isfinite(qc[np.unique(y_e)])))
                        qc_f = np.where(np.isfinite(qc), qc, q_marg)
                        for method, Q in [("marginal", np.full((n_e, K), q_marg)),
                                          ("class", np.repeat(qc_f[None, :], n_e, axis=0))]:
                            memb = gc.sets_from_class_scores(S_e, Q)
                            sizes = memb.sum(1)
                            hit = memb[np.arange(n_e), y_e]
                            worst_c = min(float(hit[y_e == c].mean())
                                          for c in np.unique(y_e)
                                          if (y_e == c).sum() >= MIN_CELL)
                            rows.append(dict(
                                head=head, seed=seed, alpha=alpha, m_cal_pat=m_pat,
                                draw=b, control=control, method=method,
                                n_cal_seg=int(len(yc_)), undefined_classes=undef,
                                n_cal_S=int(per_class_n[1]), n_cal_V=int(per_class_n[2]),
                                classes_below_floor=int(np.sum(
                                    (per_class_n > 0) & (per_class_n < floor))),
                                coverage=float(hit.mean()),
                                set_size=float(sizes.mean()),
                                defer=float((sizes >= 2).mean()),
                                worst_class_cov=worst_c,
                                cov_S=float(hit[y_e == 1].mean()) if (y_e == 1).any() else np.nan,
                                cov_V=float(hit[y_e == 2].mean()) if (y_e == 2).any() else np.nan))
    return pd.DataFrame(rows)


def exp_E(data, draws) -> pd.DataFrame:
    """How much does sharing patients flatter the reported coverage?

    Both arms are evaluated on the *same* nine evaluation patients, so the
    comparison is not confounded by test composition. The ``disjoint`` arm
    calibrates on beats of the ten pool patients; the ``shared`` arm calibrates
    on a random half of the evaluation patients' own beats -- the protocol
    implicitly used whenever MIT-BIH is split beat-wise -- and is scored on the
    other half.
    """
    rows = []
    for (head, seed), D in data.items():
        pats = np.unique(D["rec"])
        eval_pat = set(pats[::2][:9].tolist())
        ev = np.isin(D["rec"], list(eval_pat))
        S_e, y_e, rec_e = D["S"][ev], D["y"][ev], D["rec"][ev]
        S_p, y_p, rec_p = D["S"][~ev], D["y"][~ev], D["rec"][~ev]
        pool = np.unique(rec_p)
        for alpha in ALPHAS:
            rng = np.random.default_rng(zlib.crc32(f"E|{head}|{seed}|{alpha}".encode()))
            for b in range(draws):
                # disjoint: calibrate on a random half of the pool patients
                cal_pat = rng.choice(pool, size=len(pool) // 2, replace=False)
                cal = np.isin(rec_p, cal_pat)
                arms = {"disjoint": (S_p[cal], y_p[cal], np.ones(len(y_e), bool))}
                # shared: calibrate on half of the evaluation patients' own beats
                half = np.zeros(len(y_e), bool)
                half[rng.choice(len(y_e), size=len(y_e) // 2, replace=False)] = True
                arms["shared"] = (S_e[half], y_e[half], ~half)
                for arm, (S_c, y_c, te) in arms.items():
                    q = gc.conformal_quantile(S_c[np.arange(len(y_c)), y_c], alpha)
                    qc = gc.class_thresholds(S_c, y_c, alpha, K)
                    qc = np.where(np.isfinite(qc), qc, q)
                    for method, Q in [("marginal", np.full((int(te.sum()), K), q)),
                                      ("class", np.repeat(qc[None, :], int(te.sum()), axis=0))]:
                        memb = gc.sets_from_class_scores(S_e[te], Q)
                        hit = memb[np.arange(int(te.sum())), y_e[te]]
                        yy, rr = y_e[te], rec_e[te]
                        rows.append(dict(
                            head=head, seed=seed, alpha=alpha, draw=b, arm=arm,
                            method=method, n_cal=int(len(y_c)), q=q,
                            coverage=float(hit.mean()),
                            set_size=float(memb.sum(1).mean()),
                            defer=float((memb.sum(1) >= 2).mean()),
                            cov_S=float(hit[yy == 1].mean()) if (yy == 1).any() else np.nan,
                            cov_V=float(hit[yy == 2].mean()) if (yy == 2).any() else np.nan,
                            worst_patient_cov=min(float(hit[rr == r].mean())
                                                  for r in np.unique(rr)
                                                  if (rr == r).sum() >= MIN_CELL)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--only", default="ABCDE")
    args = ap.parse_args()

    groups = pd.read_csv(OUT / "patient_groups.csv", dtype={"record": str})
    data = {(h, s): load(h, s, groups) for h in HEADS for s in SEEDS}
    print(f"loaded {len(data)} models; "
          f"{len(data[('edl',42)]['y'])} held-out segments, "
          f"{len(np.unique(data[('edl',42)]['rec']))} patients", flush=True)

    if "A" in args.only:
        exp_A(data, groups).to_csv(OUT / "expA_official_split.csv", index=False)
        print("A done", flush=True)
    if "B" in args.only:
        exp_B(data, args.draws).to_csv(OUT / "expB_exchangeability.csv", index=False)
        print("B done", flush=True)
    if "C" in args.only:
        exp_C(data, args.draws).to_csv(OUT / "expC_conditioning.csv", index=False)
        print("C done", flush=True)
    if "D" in args.only:
        exp_D(data, max(50, args.draws // 2)).to_csv(OUT / "expD_sample_size.csv", index=False)
        print("D done", flush=True)
    if "E" in args.only:
        exp_E(data, args.draws).to_csv(OUT / "expE_shared_patients.csv", index=False)
        print("E done", flush=True)


if __name__ == "__main__":
    main()

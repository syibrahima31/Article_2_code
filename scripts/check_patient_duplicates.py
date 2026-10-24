"""Paper 2 (CNRIA 2026) — verification de la separation au niveau sujet.

Le meta-relecteur du round 2 signale que le split est disjoint au niveau
enregistrement mais pas au niveau patient : les enregistrements 201 et 202
proviennent du meme sujet. Ce script etablit le fait a partir des en-tetes
MIT-BIH bruts plutot que de la seule documentation, et verifie ensuite que le
split effectivement utilise est disjoint au niveau sujet.

La premiere ligne de commentaire d'un en-tete .hea porte
"<age> <sexe> <identifiants internes>" ; deux enregistrements partageant ce
quadruplet proviennent du meme sujet.

Usage:
    python scripts/check_patient_duplicates.py
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mitdb"
MANIFESTS = ROOT / "data" / "mitdb"


def subject_key(hea: Path) -> tuple[str, ...] | None:
    """Quadruplet (age, sexe, id1, id2) de la premiere ligne de commentaire."""
    comments = [l[1:].strip() for l in hea.read_text().splitlines()
                if l.startswith("#")]
    if not comments:
        return None
    # le 4e champ vaut "N/A" pour l'enregistrement 208, d'ou \S+ et non \d+
    m = re.match(r"^(-?\d+)\s+([MF?])\s+(\S+)\s+(\S+)", comments[0])
    return m.groups() if m else None


def scan_duplicates() -> dict[tuple[str, ...], list[str]]:
    keys: dict[str, tuple[str, ...]] = {}
    for hea in sorted(RAW.glob("*.hea")):
        if not hea.stem.isdigit():
            continue
        k = subject_key(hea)
        if k is not None:
            keys[hea.stem] = k
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for rec, k in keys.items():
        groups[k].append(rec)
    total = sum(1 for h in RAW.glob("*.hea") if h.stem.isdigit())
    print(f"[scan] {len(keys)}/{total} en-tetes MIT-BIH exploites dans {RAW}")
    if len(keys) != total:
        raise SystemExit(f"[FAIL] {total - len(keys)} en-tete(s) non parse(s) : "
                         "la couverture doit etre complete pour conclure")
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def split_records() -> dict[str, set[str]]:
    out = {}
    for tag in ("train", "val", "test", "ood"):
        df = pd.read_csv(MANIFESTS / f"{tag}_manifest.csv")
        out[tag] = set(df["signal_path"].str.extract(r"(\d+)_", expand=False))
    return out


def main() -> int:
    dups = scan_duplicates()
    if not dups:
        print("[scan] aucun sujet partage entre deux enregistrements")
    for key, recs in sorted(dups.items()):
        print(f"[scan] sujet partage {' '.join(key)} -> enregistrements {recs}")

    splits = split_records()
    for tag, recs in splits.items():
        print(f"[split] {tag:5s} : {len(recs)} enregistrements")

    failures = []
    for key, recs in sorted(dups.items()):
        located = {tag: sorted(set(recs) & s) for tag, s in splits.items()}
        located = {t: v for t, v in located.items() if v}
        print(f"[check] sujet {' '.join(key)} : "
              + ", ".join(f"{t}={v}" for t, v in located.items()))
        # un sujet ne doit pas alimenter a la fois la selection et l'evaluation
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if a in located and b in located:
                failures.append((key, a, b))
                print(f"[FAIL] sujet {' '.join(key)} present dans {a} ET {b}")

    if failures:
        print(f"\n[resultat] separation au niveau sujet VIOLEE ({len(failures)} cas)")
        return 1
    print("\n[resultat] separation au niveau sujet VERIFIEE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

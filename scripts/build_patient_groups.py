"""Article 7 — patient-level group table for group-conditional conformal coverage.

MIT-BIH record headers carry, in their comment lines, the patient's age, sex and
the drug therapy in force during the recording. Drug therapy is the only
comorbidity-bearing metadata the database exposes, and it is used here as a
*documented proxy* for the comorbidity strata that MIMIC-IV-ECG will provide
directly (ICD-10 + laboratory). The grouping code is deliberately isolated in
this file so that the switch to MIMIC-IV changes the group definition and
nothing else in the pipeline.

Output: outputs/article7/patient_groups.csv (one row per record).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mitdb"
OUT = ROOT / "outputs" / "article7"

# Therapeutic classes of the drugs named in the MIT-BIH headers.
# CV = cardiovascular; NCD = non-communicable, non-cardiovascular disease.
DRUG_CLASS = {
    "digoxin":            ("cardiac_glycoside", "CV"),
    "lasix":              ("diuretic", "CV"),
    "hydrochlorthiazide": ("diuretic", "CV"),
    "hydrodiuril":        ("diuretic", "CV"),
    "hygroton":           ("diuretic", "CV"),
    "diapres":            ("diuretic", "CV"),
    "aldomet":            ("antihypertensive", "CV"),
    "inderal":            ("beta_blocker", "CV"),
    "isordil":            ("nitrate", "CV"),
    "nitropaste":         ("nitrate", "CV"),
    "quinidine":          ("antiarrhythmic", "CV"),
    "quinaglute":         ("antiarrhythmic", "CV"),
    "pronestyl":          ("antiarrhythmic", "CV"),
    "norpace":            ("antiarrhythmic", "CV"),
    "coumadin":           ("anticoagulant", "CV"),
    "heparin":            ("anticoagulant", "CV"),
    "kcl":                ("electrolyte", "CV"),
    "dilantin":           ("antiepileptic", "NCD"),
    "xyloprim":           ("urate_lowering", "NCD"),
}


def parse_header(path: Path) -> dict:
    lines = path.read_text().splitlines()
    rec = path.stem
    leads = [l.split()[-1] for l in lines[1:] if ".dat" in l]
    comments = [l[1:].strip() for l in lines if l.startswith("#")]

    age, sex = -1, "?"
    if comments:
        m = re.match(r"^(-?\d+)\s+([MF?])", comments[0])
        if m:
            age, sex = int(m.group(1)), m.group(2)

    drugs: list[str] = []
    if len(comments) > 1:
        raw = [d.strip() for d in comments[1].split(",")]
        drugs = [d for d in raw if d and d.lower() != "none"]

    classes, systems = set(), set()
    for d in drugs:
        key = d.lower()
        if key in DRUG_CLASS:
            cls, sysm = DRUG_CLASS[key]
            classes.add(cls)
            systems.add(sysm)
        else:  # unknown drug: counted, but not attributed to a system
            classes.add(key)

    n_class = len(classes)
    if n_class == 0:
        burden = "T0_none"
    elif n_class == 1:
        burden = "T1_mono"
    else:
        burden = "T2_poly"

    return {
        "record": rec,
        "age": age,
        "sex": sex,
        "age_band": "unknown" if age < 0 else ("A_lt60" if age < 60 else "B_ge60"),
        "primary_lead": leads[0] if leads else "?",
        "lead_config": "MLII" if leads and leads[0] == "MLII" else "non_MLII",
        "n_drugs": len(drugs),
        "n_drug_classes": n_class,
        "drugs": ";".join(drugs) if drugs else "none",
        "drug_classes": ";".join(sorted(classes)) if classes else "none",
        "therapy_burden": burden,
        "cv_therapy": "CV" in systems,
        "ncd_therapy": "NCD" in systems,
        "cardiac_glycoside": "cardiac_glycoside" in classes,
        "antiarrhythmic": "antiarrhythmic" in classes,
    }


def main() -> None:
    rows = [parse_header(p) for p in sorted(RAW.glob("*.hea"))]
    df = pd.DataFrame(rows)

    # attach the split each record belongs to
    split_of: dict[str, str] = {}
    for split in ["train", "val", "test", "ood"]:
        man = pd.read_csv(ROOT / "data" / "mitdb" / f"{split}_manifest.csv")
        recs = man["signal_path"].str.extract(r"segments/(\d+)_")[0].unique()
        for r in recs:
            split_of.setdefault(r, "")
            split_of[r] += ("+" if split_of[r] else "") + split
    df["splits"] = df["record"].map(split_of).fillna("unused")

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "patient_groups.csv", index=False)

    held = df[df["splits"].str.contains("val|test", regex=True, na=False)]
    print(f"{len(df)} records, {len(held)} held-out (val/test) records\n")
    for col in ["sex", "age_band", "therapy_burden", "lead_config", "ncd_therapy",
                "cardiac_glycoside"]:
        print(f"[{col}] held-out records per level:")
        print(held.groupby([col, "splits"]).size().unstack(fill_value=0).to_string())
        print()


if __name__ == "__main__":
    main()

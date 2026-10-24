"""Article 6 — identifiability of the epistemic/aleatoric decomposition.

Two experiments, one per subcommand.

``sweep`` (interventional, synthetic)
    Trains one hybrid model per point of an (epistemic, aleatoric) grid built by
    :mod:`src.uq.synthetic_uq`, where the aleatoric ground truth is known in
    closed form and the epistemic level is set by the training-set size. Each
    fitted model is decomposed into its three channels, and the channels are
    regressed on the two knobs. The condition number of that response matrix is
    the identifiability verdict.

``retro`` (retrospective, real models)
    Applies the intrinsic diagnostic to hybrid checkpoints already trained on
    MIT-BIH (Articles 2 and 3), which cannot be intervened on. It reports
    posterior contraction and channel entanglement, either of which falsifies a
    decomposition claim.

Examples
--------
    python -m scripts.run_identifiability sweep --levels 0 0.5 1.0 --seeds 42 43 44
    python -m scripts.run_identifiability retro --checkpoints "outputs/mitdb_article_seed*/checkpoints/hybrid.pt"
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import DataConfig, build_dataloaders
from src.losses.hybrid_loss import HybridEDLBNNLoss
from src.models import HybridBNNEDLModel
from src.training.experiments import ExperimentConfig, _fit_single_model
from src.uq.decomposition import decompose_dirichlet_mc
from src.uq.identifiability import (
    collect_mc_outputs,
    diagnose,
    diagnose_model,
    posterior_contraction,
    response_matrix,
)
from src.uq.synthetic_uq import make_synthetic_uq
from src.utils.reproducibility import set_seed


def _synthetic_experiment_config(seed: int, device: str, epochs: int, out_dir: Path) -> ExperimentConfig:
    """Training protocol for the synthetic sweep.

    Deliberately the same estimator as the ECG models -- same hybrid loss, same
    KL warmup, same evidence cap -- so a conclusion drawn here transfers to the
    trained models of Articles 2 and 3.
    """
    return ExperimentConfig(
        seed=seed,
        epochs=epochs,
        lr=1e-3,
        beta_max=0.001,
        beta_warmup_epochs=10,
        phase1_epochs=3,
        early_stopping_patience=0,          # fixed budget: comparability across knobs
        early_stopping_min_delta=0.0,
        min_epochs_before_early_stop=epochs,
        weight_decay=1e-4,
        max_grad_norm=1.0,
        use_lr_scheduler=False,
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=5,
        lr_scheduler_min_lr=1e-6,
        label_smoothing=0.0,
        use_focal_loss=False,
        focal_gamma=1.0,
        focal_alpha=0.0,
        use_class_weights=False,            # synthetic classes are balanced
        class_weight_smoothing=1.0,
        max_class_weight=5.0,
        cls_loss_weight_start=1.0,
        cls_loss_weight_end=1.0,
        edl_loss_weight_start=1.0,
        edl_loss_weight_end=1.0,
        edl_var_weight_start=0.2,
        edl_var_weight_end=1.0,
        edl_evidence_cap=20.0,
        final_finetune_epochs=0,
        final_finetune_lr_factor=0.5,
        final_finetune_cls_boost=1.0,
        device=device,
        num_classes=5,
        mc_passes=30,
        val_mc_passes=3,
        ensemble_size=1,
        output_dir=str(out_dir),
        checkpoint_dir=str(out_dir / "checkpoints"),
    )


def _tensor_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    ds.labels = y.tolist()  # type: ignore[attr-defined]  # class-weight estimator reads this
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def analyse_sweep(df: pd.DataFrame, out_dir: Path, seeds: list[int], levels: list[float]) -> int:
    """Response-matrix analysis of a finished sweep, from its per-run table.

    Separated from training so the analysis can be revisited without paying for
    the fits again.
    """
    averaged = (
        df.groupby(["epistemic_level", "aleatoric_level"], as_index=False)[
            ["epistemic", "distributional", "aleatoric", "true_aleatoric"]
        ]
        .mean()
        .to_dict("records")
    )
    analysis = response_matrix(averaged)

    # Same regression on the ground truth: the reference the model is judged against.
    reference = response_matrix(averaged, channels=("epistemic", "distributional", "true_aleatoric"))

    summary = {
        "model": analysis.as_row(),
        "ground_truth_reference": reference.as_row(),
        "n_sweep_points": len(averaged),
        "seeds": seeds,
        "levels": levels,
    }
    with open(out_dir / "response_matrix.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== response matrix: model channels (rows) vs knobs (cols) ===")
    frame = pd.DataFrame(analysis.jacobian, index=analysis.channels, columns=analysis.knobs)
    frame["R2"] = [analysis.r_squared[c] for c in analysis.channels]
    print(frame.to_string())

    print("\n=== reference: ground-truth aleatoric entropy ===")
    ref_frame = pd.DataFrame(reference.jacobian, index=reference.channels, columns=reference.knobs)
    ref_frame["R2"] = [reference.r_squared[c] for c in reference.channels]
    print(ref_frame.loc[["true_aleatoric"]].to_string())

    print(f"\nmodel     kappa={analysis.condition_number:.2f}  selectivity={analysis.selectivity}")
    print(f"reference kappa={reference.condition_number:.2f}  selectivity={reference.selectivity}")
    print(f"VERDICT (model)     = {analysis.verdict}")
    print(f"VERDICT (reference) = {reference.verdict}")
    print(f"\nwritten to {out_dir}")
    return 0


def run_sweep(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    if args.analyze_only:
        runs_csv = out_dir / "sweep_runs.csv"
        if not runs_csv.exists():
            raise SystemExit(f"{runs_csv} not found; run the sweep first.")
        df = pd.read_csv(runs_csv)
        return analyse_sweep(df, out_dir, sorted(df["seed"].unique().tolist()),
                             sorted(df["aleatoric_level"].unique().tolist()))

    records: list[dict[str, float]] = []
    for seed in args.seeds:
        for e_level in args.levels:
            for a_level in args.levels:
                set_seed(seed)
                data = make_synthetic_uq(
                    aleatoric_level=a_level,
                    epistemic_level=e_level,
                    num_classes=5,
                    input_length=args.input_length,
                    n_test=args.n_test,
                    seed=seed,
                )

                # Hold out a fifth of the (already size-controlled) training set
                # for model selection, so no test information leaks in.
                n_val = max(16, int(0.2 * len(data.y_train)))
                train_loader = _tensor_loader(data.x_train[n_val:], data.y_train[n_val:], args.batch_size, True)
                val_loader = _tensor_loader(data.x_train[:n_val], data.y_train[:n_val], args.batch_size, False)
                test_loader = _tensor_loader(data.x_test, data.y_test, args.batch_size, False)

                cell = out_dir / f"seed{seed}_e{e_level}_a{a_level}"
                cell.mkdir(parents=True, exist_ok=True)
                exp_cfg = _synthetic_experiment_config(seed, device, args.epochs, cell)

                model = HybridBNNEDLModel(
                    input_length=args.input_length,
                    hidden_dim=128,
                    bayes_hidden_dim=64,
                    num_classes=5,
                    evidence_cap=20.0,
                    backbone_type="mlp",
                ).to(device)

                model = _fit_single_model(
                    model_name="hybrid",
                    model=model,
                    optimizer=Adam(model.parameters(), lr=exp_cfg.lr, weight_decay=exp_cfg.weight_decay),
                    hybrid_criterion=HybridEDLBNNLoss(num_classes=5),
                    cfg=exp_cfg,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    checkpoint_path=cell / "hybrid.pt",
                    log_prefix=f"sweep e={e_level} a={a_level} seed={seed}",
                )

                alphas, y_true = collect_mc_outputs(model, test_loader, exp_cfg.mc_passes, device)
                decomposition = decompose_dirichlet_mc(alphas)
                report = diagnose(decomposition, alphas, posterior_contraction(model))

                accuracy = float((decomposition.mean_probs.argmax(axis=1) == y_true).mean())
                # Does the model's aleatoric channel track the *known* aleatoric
                # uncertainty? This is the check real data can never provide.
                corr_true = float(np.corrcoef(decomposition.aleatoric, data.true_aleatoric)[0, 1])

                record = {
                    "seed": seed,
                    "epistemic_level": e_level,
                    "aleatoric_level": a_level,
                    "sigma": data.sigma,
                    "n_train": data.n_train,
                    "accuracy": accuracy,
                    "true_aleatoric": data.mean_true_aleatoric,
                    "corr_aleatoric_vs_truth": corr_true,
                    **decomposition.means(),
                    **report.as_row(),
                }
                records.append(record)
                print(
                    f"[sweep] seed={seed} e={e_level} a={a_level} "
                    f"acc={accuracy:.3f} ep={record['epistemic']:.4f} "
                    f"dist={record['distributional']:.4f} al={record['aleatoric']:.4f} "
                    f"(true_al={data.mean_true_aleatoric:.4f}) {report.verdict}"
                )

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "sweep_runs.csv", index=False)
    return analyse_sweep(df, out_dir, list(args.seeds), list(args.levels))


def run_retro(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(args.checkpoints))
    if not paths:
        raise SystemExit(f"No checkpoint matched {args.checkpoints!r}")

    data_cfg = DataConfig(
        input_length=args.input_length,
        num_classes=args.num_classes,
        train_samples=0,
        val_samples=0,
        test_samples=args.test_samples,
        ood_samples=args.ood_samples,
        batch_size=256,
        dataset_type="manifest",
        manifest_root=args.manifest_root,
        train_manifest="train_manifest.csv",
        val_manifest="val_manifest.csv",
        test_manifest="test_manifest.csv",
        ood_manifest="ood_manifest.csv",
    )
    _, _, test_loader, ood_loader = build_dataloaders(data_cfg, seed=0)

    rows: list[dict[str, object]] = []
    for path in paths:
        model = HybridBNNEDLModel(
            input_length=args.input_length,
            hidden_dim=args.hidden_dim,
            bayes_hidden_dim=args.bayes_hidden_dim,
            num_classes=args.num_classes,
            evidence_cap=args.evidence_cap,
            backbone_type=args.backbone,
        ).to(args.device)
        model.load_state_dict(torch.load(path, map_location=args.device))

        for split, loader in (("test_id", test_loader), ("ood", ood_loader)):
            report, decomposition = diagnose_model(model, loader, args.mc_passes, args.device)
            row = {"checkpoint": path, "split": split, **report.as_row()}
            rows.append(row)
            print(
                f"[retro] {Path(path).parts[-3]:<24} {split:<8} "
                f"ep={report.channel_means['epistemic']:.5f} "
                f"dist={report.channel_means['distributional']:.5f} "
                f"al={report.channel_means['aleatoric']:.5f} "
                f"sigma_ratio={report.posterior.get('posterior_sigma_ratio', float('nan')):.4f} "
                f"-> {report.verdict}"
            )
            del decomposition

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "retrospective_diagnostic.csv", index=False)

    print("\n=== verdicts across checkpoints ===")
    print(df.groupby(["split", "verdict"]).size().to_string())
    print(f"\nwritten to {out_dir / 'retrospective_diagnostic.csv'}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Identifiability diagnostics (Article 6).")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sweep", help="interventional diagnostic on controlled synthetic data")
    s.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    s.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    s.add_argument("--epochs", type=int, default=40)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--input-length", type=int, default=128)
    s.add_argument("--n-test", type=int, default=2048)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", default="outputs/identifiability/sweep")
    s.add_argument("--analyze-only", action="store_true",
                   help="redo the response-matrix analysis from an existing sweep_runs.csv")
    s.set_defaults(func=run_sweep)

    r = sub.add_parser("retro", help="retrospective diagnostic on trained checkpoints")
    r.add_argument("--checkpoints", default="outputs/mitdb_article_seed*/checkpoints/hybrid.pt")
    r.add_argument("--backbone", default="mlp")
    r.add_argument("--input-length", type=int, default=500)
    r.add_argument("--hidden-dim", type=int, default=256)
    r.add_argument("--bayes-hidden-dim", type=int, default=128)
    r.add_argument("--num-classes", type=int, default=5)
    r.add_argument("--evidence-cap", type=float, default=20.0)
    r.add_argument("--mc-passes", type=int, default=30)
    r.add_argument("--manifest-root", default="data/mitdb")
    r.add_argument("--test-samples", type=int, default=0, help="0 = full test split")
    r.add_argument("--ood-samples", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--out", default="outputs/identifiability")
    r.set_defaults(func=run_retro)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(args.func(args))

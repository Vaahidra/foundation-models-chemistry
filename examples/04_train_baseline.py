"""Train a RandomForest solubility baseline and compare representations.

Run: uv run examples/04_train_baseline.py

Every row uses the same model and split; only the encoder changes. That is the
exact protocol the foundation-model benchmark (ROADMAP Phase 2) will reuse.
The bundled set has ~60 molecules, so treat the numbers as a smoke test.
"""

from fm_chemistry import (
    DescriptorEncoder,
    FingerprintEncoder,
    load_esol_sample,
    run_baseline,
)


def main() -> None:
    df = load_esol_sample()
    encoders = [FingerprintEncoder(), FingerprintEncoder(counts=True), DescriptorEncoder()]

    header = f"{'encoder':<28} {'split':<9} {'n_test':>6} {'RMSE':>6} {'MAE':>6} {'R2':>6}"
    print(header)
    print("-" * len(header))
    for split in ("random", "scaffold"):
        mean_rmse = None
        for encoder in encoders:
            report = run_baseline(df["smiles"], df["logS"], encoder=encoder, split=split)
            m = report.test_metrics
            mean_rmse = report.mean_predictor_metrics.rmse
            print(
                f"{report.encoder:<28} {split:<9} {len(report.test_indices):>6} "
                f"{m.rmse:>6.2f} {m.mae:>6.2f} {m.r2:>6.2f}"
            )
        print(f"{'(predict train mean)':<28} {split:<9} {'':>6} {mean_rmse:>6.2f}")
        print()


if __name__ == "__main__":
    main()

# Neighbor-SBOA-Haar-DIR-Net

Research code for *A Neighbor-SBOA-Tuned Dual-Branch Network With Adaptive Fusion For Lithium-Ion Battery State Of Health Estimation* by Panke Qin, Yihe Dong, Weiwei Kang, Yue Zhang, Zhenwei Liu, Lingli Song, Qingjing Zhong, Ming Xu, and Jingwen Guo.

The model predicts the next observed state of health (SOH) from a history of ten health indicators (HI1-HI10) and measured SOH. A one-level Haar transform splits each history window into a trend and a detail component. DTAM encodes the trend and dilated causal convolution (DCC) encodes the detail. A feature gate fuses the branches, and a Kolmogorov-Arnold network maps the fused features to the SOH prediction. The final Haar fits inherit cell-specific settings from the validation-only Neighbor-SBOA search with EMA.

## Getting Started

Run the commands from the repository root. The reference environment uses Linux, Python 3.13.9, and CPU PyTorch 2.15.0.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements.txt
```

Fetch the author modules before running the TimeXer and TimeFilter baselines. The fetch script uses the original commits and checks the SHA-256 of each file against the research archive. The downloads stay in local, Git-ignored directories. [TimeXer](https://github.com/thuml/TimeXer/tree/76011909357972bd55a27adba2e1be994d81b327) · [TimeFilter](https://github.com/TROUBADOUR000/TimeFilter/tree/dffde87e4fff0fdeeebbacde03dc1e432e15b3a1)

```bash
python scripts/fetch_upstream.py TimeXer TimeFilter
```

## Data

The bundled CSV contains the exact 3,745 observations used to model CALCE cells CS2_35, CS2_36, CS2_37 and CS2_38, including the chronological splits and 752 aligned test targets. The source workbooks are available from CALCE and listed with their original filenames and checksums. The commands below start from the processed modeling data. [Modeling CSV](data/calce_soh.csv) · [Workbook manifest](data/raw_workbook_manifest.csv) · [CALCE Battery Data](https://calce.umd.edu/battery-data#CS2)

During training, augmentation multiplies the historical and target SOH by the same factor drawn from [0.13, 1.0]. The per-cell min-max bounds account for these factors and are computed from the training split. Validation and test use measured SOH with the same normalization. Metrics are computed after transforming predictions back to the original SOH ratio.

## Evaluate

Use the bundled selected checkpoints for the Haar model and its 12 variants at seeds 101, 211, and 307.

```bash
python ablations/haar/run_haar.py --output-dir runs/haar_evaluation
```

Evaluate the nine baselines on the matching targets.

```bash
for model in Ridge Transformer BiLSTM GRU LSTM CNN DLinear TimeXer TimeFilter; do
    python baselines/matched_protocol/evaluate_baselines.py "$model" --output-dir runs/baseline_evaluation
done
```

| Manuscript results | Files |
| --- | --- |
| Tables 6, 9 and 10, Haar model and ablations | [Per-cell metrics](results/haar_ablation/metrics.csv) · [Test RMSE by variant](results/haar_ablation/test_rmse.csv) · [Point forecasts](results/haar_ablation/predictions.csv) |
| Table 7, nine baselines | [Metrics and point forecasts by model](results/baselines/) |
| Table 8, initial EMA search and refinement | [Selected parameters](results/ema_reference/selected_parameters.csv) · [Selection records](results/ema_reference/selection.json) |

Across four cells and three seeds, the full model yields a mean test RMSE of 0.7479 percentage points. Its paired no-DCC variant yields 0.7919. The raw-window DTAM + KAN variant yields 0.7223.

## Train

Refit the Haar configurations using the archived settings and selected Haar level. The default retraining command reuses the full and no-DCC checkpoints and retrains the other 11 variants. Add `--refit-controls` to retrain all 13 configurations.

```bash
python ablations/haar/run_haar.py --phase retrain --workers 4 --output-dir runs/haar_retraining
```

Rerun the initial EMA hyperparameter search or the matched search for a baseline. Both use validation RMSE for selection. Each baseline search uses the bundled EMA reference protocol, the shared budget and model-specific search dimensions.

```bash
python ema_reference/train_ema.py --workers 4 --output-dir runs/ema_search
python baselines/matched_protocol/run_baselines.py Ridge --phase search --workers 4 --output-dir runs/baseline_search
```

To evaluate a new baseline search, run the search command for all nine models under the same output root and supply that root with `--baseline-root` to the evaluation script. The evaluator checks that all nine models have completed validation selection before evaluating a model.

The modeling CSV and selected checkpoint bytes match the research archive. The English paths and source changes are reflected in the packaged protocol and selection checksums. Original protocol, selection, and affected source hashes are listed in the provenance file. [Archive provenance](results/archive_provenance.json)

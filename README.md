# Cross-Protocol Observation for Intrusion Detection in EV Charging Systems

Code and data for the paper:

> Seohyun Kim, Jungwoo Park, Sejun Ahn, Hyunjun Lee, and Sanghoon Jeon.
> "Cross-Protocol Observation for Intrusion Detection in EV Charging Systems: A Controlled Evaluation Across ISO 15118 and OCPP."
> AID 2026 Workshop, PRDC 2026. <!-- TODO: pages, DOI -->

Data: Zenodo, [doi:10.5281/zenodo.24492526](https://doi.org/10.5281/zenodo.24492526)

## Overview

All experiments run on an EVerest software-in-the-loop (SIL) stack: EVCC simulator, SECC, and a mock CSMS in Docker containers on one host. No real vehicle, charger, or backend was involved.

This repository contains the feature extraction, rules, models, and analysis scripts behind every number in the paper, the attack and collection scripts, and the EVerest patch used for A3-MV/SC. `MANIFEST.tsv` records the source branch, commit, and sha256 of every file as it was before release edits.

## Attack Names

The code and data use the names from development. The paper uses different names.

| Paper | Code / data name | Folder |
|---|---|---|
| A1 ISO value manipulation | A1 | `A1/` |
| A2 ID token spoofing | A2 | `A2/` |
| A3-ST forged end (RT07) | A4 RT07 | `A3-ST-MB/` |
| A3-MB dropped reports (RT05) | A4 RT05 | `A3-ST-MB/` |
| A3-MV metered value forgery | A4MV | `A3-MV-SC/` |
| A3-SC SoC forgery | A4SV | `A3-MV-SC/` |

## Layout

```
common/        paths.py (data, results, UTC), rv_rt_verify.py
env/           standard mock CSMS, normal-v2 mock, collect/ (normal data collection)
A1/ A2/ A3-ST-MB/ A3-MV-SC/
  attack/      injection, attack mocks, collection scripts (SIL only)
  features/    feature extraction
  rules/       rule baselines (RT/RV) and latency
  models/      LogReg / RF / XGBoost evaluation
  review/      (A3-MV-SC) analyses added during review
A1/paper_snapshot/   normal-side A1 features used in the paper (see Known Differences)
MANIFEST.tsv
```

## Setup

Python 3.12.3.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Download the data from Zenodo and extract it to `data/` (or set `PRDC_DATA`). The expected layout is `data/normal/`, `data/A1/`, `data/A2/`, `data/A3-ST-MB/`, `data/A3-MV-SC/`. Results go to `results/` (or set `PRDC_RESULTS`).

`data/` is where the Zenodo zips are extracted: each zip unpacks to its own folder, so run `unzip <name>.zip -d data/` for each of the five. `data/` and `results/` are not tracked by git.

Timestamps in the logs have no time zone, and the original experiments ran in UTC containers. `common/paths.py` sets `TZ=UTC` when imported, so you do not need to set it. If you run `A1/rules/verify_rv_violations.py` or `A3-MV-SC/features/a4_gate_check.py` on their own, set `TZ=UTC` first.

## Reproducing the Paper

Run from the repository root, in the order below. Lines marked `[paper]` produce numbers reported in the paper. Lines marked `[supp]` are intermediate steps or supplementary checks. Times were measured on a shared 48-core server at low priority and are upper bounds.

### A1

```bash
python A1/features/a1_feature_extract.py --data-dir data/A1/a1_batch1          # ~1 s   [supp]
python A1/features/a1_feature_extract.py --data-dir data/A1/a1_batch2          # ~1 s   [supp]
python A1/features/a1_feature_extract.py --data-dir data/A1/a1_lowint_batch1   # ~1 s   [supp]
python A1/features/a1_feature_extract.py --data-dir data/A1/a1_lowint_batch2   # ~1 s   [supp]
python A1/features/a1_feature_extract_normal.py                                # ~3 s   [paper] 36/29/90 features, 75 v2 normal sessions
python A1/models/a1_train_baseline.py                                          # ~15 s  [supp]  confound and LOBO checks
python A1/models/a1_lowintensity_train.py                                      # ~69 s  [paper] 5% ISO-only F1, RV05 12% F1 0.96
python A1/models/a1_count_value_ablation.py                                    # ~2 min [paper] count-only F1 (six features)
python A1/models/a1_count_value_ablation_lowint.py                             # ~2 min [paper] count-only F1, low intensity
```

To reproduce the A1 numbers exactly as printed in the paper, see Known Differences.

### A2

```bash
python A2/features/a2_feature_extract.py              # ~1 s    [paper] 36/64/106 features, 17,988 windows, 992 attack
python A2/models/a2_baseline_v2.py                    # ~102 s  [paper] 1 s raw-count F1 (ISO 0.27, OCPP 0.19, concat 0.29), cross 0.84-0.85
python A2/rules/a2_rt09_rule_baseline.py              # ~2 s    [paper] RT09 F1 0.976 (P 1.00, R 0.95)
python A2/models/a2_importance_and_fp_analysis.py     # ~10 s   [supp]  out-of-fold predictions for a2_latency
python A2/models/a2_ocpp_only_roll_ablation.py        # ~61 s   [paper] 6 s trailing sums (OCPP-only 0.86-0.87, ISO-only 0.75-0.86)
python A2/rules/a2_latency.py                         # ~23 s   [paper] 192 intervals, median 0 s, max 1 s, RT09 misses 3
```

### A3-ST/MB

```bash
python A3-ST-MB/features/feature_extract.py           # ~6 s    [supp]
python A3-ST-MB/models/a4_retrain_v2.py               # ~20 s   [paper] RT05/RT07 32/32, 0/165 FP, F1 1.000 (Table III)
python A3-ST-MB/rules/a3_rule_latency.py              # ~5 s    [paper] RT07 median delay 4.4 s
python A3-ST-MB/models/train_baseline.py              # ~14 s   [supp]  ML baseline
python A3-ST-MB/models/ablation_confound.py           # ~25 s   [supp]
python A3-ST-MB/models/batch_sensitivity_scan.py      # ~1 s    [supp]
python A3-ST-MB/models/low_d_reablation.py            # ~16 s   [supp]
python A3-ST-MB/models/fpr_baseline.py                # ~8 s    [supp]
python A3-ST-MB/models/fpr_small_only_check.py        # ~8 s    [supp]
python A3-ST-MB/models/count_value_ablation.py        # ~30 s   [supp]
python A3-ST-MB/models/step1_importance_and_scan.py   # ~2 s    [supp]
python A3-ST-MB/models/step2_ablation.py              # ~124 s  [supp]
```

The supplementary A3-ST/MB checks were first run on an earlier 20-attack-session version of the data (`baseline_20260819.json`). With the released 32-session data, some of their values differ. No paper number depends on them.

### A3-MV/SC

```bash
python A3-MV-SC/features/a4mv_feature_extract.py      # ~15 s   [paper] 17/19/39 features
python A3-MV-SC/models/a4mv_train_eval.py             # ~29 s   [supp]
python A3-MV-SC/features/a4mv_sv_diagnostics.py       # ~16 s   [supp]  input for a4sv_matched_ocpp
python A3-MV-SC/review/a4mv_tablev_n0.py              # ~3 min  [paper] Table IV, A3-MV rows
python A3-MV-SC/review/a4mv_rf_operating_point.py     # ~81 s   [paper] Table IV, A3-SC rows; RF at 0.5 (FP 0/60, 1/60; MV 16/16, 13/16; SC 4-6/8)
python A3-MV-SC/review/a4sv_matched_ocpp.py           # ~6 min  [paper] SoC-matched analysis (n=72), KDE reference, XGBoost footnote
python A3-MV-SC/review/a4mv_lobo_same_cond.py         # ~46 s   [paper] LOBO with and without 2% noise
python A3-MV-SC/review/a4mv_leakfix.py                # ~6 min  [paper] 2% noise (OCPP-only RF 0.45-0.66, cross >= 0.95)
python A3-MV-SC/review/a4mv_rule_fpr.py               # ~2 s    [paper] RV04 false alarms with 2% noise (5/60; 0 at 6%)
python A3-MV-SC/review/a4mv_leakfix_nullcheck.py      # ~5 s    [supp]
python A3-MV-SC/review/a4mv_leakfix_summarize.py      # ~3 s    [supp]  figure
python A3-MV-SC/review/a4sv_matched_plot.py           # ~1 s    [supp]  figure
python A3-MV-SC/review/a4mv_kbound.py                 # ~7-35 min [supp] figure
python A3-MV-SC/review/a4mv_r1c3_checks.py            # ~11 min [supp]  needs kbound and leakfix outputs
python A3-MV-SC/review/a4mv_rf_ci.py                  # ~16 s   [supp]
```

Table IV: the A3-MV rows are in `results/A3-MV-SC/tableV_n0/tableV_n0_full.csv` (columns `S-*_RandomForest_N0_fold_auroc`). The A3-SC rows are `fold_auroc_mean` for `task=A3-SC` in `results/A3-MV-SC/rf_operating_point/rf_operating_points.csv`.

## Known Differences

- A1 XGBoost. In the paper, the normal-side A1 features were extracted before a fix that widens the ISO window by 5 s (commit b2fc788), while the attack-side features used the fixed code. With the current code for both sides, XGBoost ISO-only F1 at 5% is 0.907 instead of 0.828, and one LOBO XGBoost recall is 1.000 instead of 0.958. LogReg and RF results and the conclusions do not change. To reproduce the paper numbers exactly, run the A1 commands above, then:

  ```bash
  cp A1/paper_snapshot/*.csv results/A1/normal/
  python A1/models/a1_train_baseline.py
  python A1/models/a1_lowintensity_train.py
  ```

- A3-ST/MB RT07 delay. The paper's median 4.4 s was first computed on the 2026-08-11 batch (10 RT07 sessions). On all 16 RT07 sessions the median is also 4.4 s (max 8.9 s).
- A3-SC XGBoost footnote. The bootstrap 95% CI for XGBoost OCPP-only is [0.55, 0.78] here and [0.55, 0.80] in the paper. The point estimate 0.67 is the same. The paper's CSV came from an earlier run whose random stream differed.
- Labels. Comments and output labels were translated to English for release. Label strings in output CSVs may differ from the original runs. Numbers do not.

## Test Certificates

The logs contain EVerest SIL test PKI settings, including test certificates and the default test key password. These are EVerest test defaults, not secrets, and were never used on a real device. No private key is included.

## Container Defaults

Some defaults point to container paths: `common/rv_rt_verify.py --data-dir /root/data`, and `CTRL_FILE` in `env/csms_ocpp201_v2.py` (override with `NORMAL_V2_CTRL_FILE`).

## EVerest

- EVerest `a5d355d` for all datasets except A3-MV/SC.
- A3-MV/SC used `cbb587c`, which is `a5d355d` plus `A3-MV-SC/attack/everest_a5d355d_to_cbb587c.patch` (4 files; two environment-gated report patches that are inert in benign sessions).

## Responsible Use

The attack code targets a local SIL setup and a mock CSMS that intentionally skips concurrent-session checks (CVE-2023-49957). Do not run it against real chargers or backends.

## License

- Code: MIT (see `LICENSE`).
- Data (Zenodo): CC BY 4.0.
- EVerest patch (`A3-MV-SC/attack/everest_a5d355d_to_cbb587c.patch`): Apache-2.0, following EVerest's license.

## Citation

Paper: <!-- TODO: BibTeX after publication -->

Dataset:

```bibtex
@misc{kim2026prdcdata,
  author    = {Kim, Seohyun and Park, Jungwoo and Ahn, Sejun and Lee, Hyunjun and Jeon, Sanghoon},
  title     = {Dataset for: Cross-Protocol Observation for Intrusion Detection in EV Charging Systems: A Controlled Evaluation Across ISO 15118 and OCPP},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24492526},
  url       = {https://doi.org/10.5281/zenodo.24492526}
}
```

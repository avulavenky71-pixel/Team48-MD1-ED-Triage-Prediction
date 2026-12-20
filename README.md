# MD1 • Predicting hospital admission at emergency department triage

**Team 48 | 22AIE213 | Machine learning capstone | Review 2**

Can TabPFN estimate admission risk from 500 labelled visits as well as a tuned boosting model? This repository contains a working synthetic demonstration and an experimental runner for preprocessed MIMIC-IV-ED benchmark files. The clinical comparison is pending. This project is for coursework only.

![Proposed study workflow](methodology.png)

## Run the synthetic demonstration

On Windows, install Python 3.12 and double-click **run_demo.bat** after extracting the folder. Internet access is required for package installation. Alternatively, in Command Prompt in this folder run:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe test_project.py
.venv\Scripts\python.exe main.py
```

On Linux or macOS, create an environment with `python3 -m venv .venv`, activate with `source .venv/bin/activate`, then run `python -m pip install -r requirements.txt`, `python test_project.py` and `python main.py`.

## What the demo checks

The generator in data.py creates 2,500 fictional visits. It uses an arbitrary formula to simulate admissions. The first 2,000 rows form the training pool and the last 500 form the fixed test set. No patient records are included. Three seeds (42, 67, 101) produce nested training samples. Each model sees the same samples.

**Synthetic example only — mean scores on 500 fictional test visits, training size 2,000.**

| Model | AUROC | Average precision | Brier score |
|---|---:|---:|---:|
| Logistic regression | 0.7342 | 0.6535 | 0.2052 |
| Histogram gradient boosting | 0.7332 | 0.6503 | 0.2050 |
| Multilayer perceptron | 0.7053 | 0.6235 | 0.2142 |

The small difference between the first two models describes this generator only. These results cannot establish clinical accuracy or TabPFN performance. See [all synthetic training sizes](synthetic_summary.csv). The checked run used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. Results can vary across versions.

## Experiment design

- Logistic regression and an independent scikit-learn MLP use fixed settings. The MLP is a comparison model. Exact reproduction of the original neural network requires running the upstream notebook.
- Histogram boosting is the built-in demonstration model. For boosting models, select depth (3 or 6) and learning rate (0.03 or 0.1) by validation AUROC on a stratified 20% holdout, then refit on the sample.
- Numeric medians, scaling and category encodings are fitted within each training partition. Only the explicit triage features enter the model.
- With the optional TabPFN adapter, samples above 5,000 are randomly partitioned into blocks of at most 5,000 visits. The final probability is the arithmetic mean of the block predictions. Record the exact weights, licence, hardware and upstream commit for any formal run.
- Add `--ablations` to repeat with acuity removed and with the six vital signs removed. Use `python main.py --models lr --ablations` for a quick synthetic check.

## Authorised benchmark workflow

1. Obtain [PhysioNet MIMIC-IV-ED access](https://physionet.org/content/mimic-iv-ed/2.2/) and required linked MIMIC-IV access. Follow the applicable agreements and institutional rules. Work only on an approved secure server.
2. Follow the [Xie et al. benchmark](https://github.com/nliulab/mimic4ed-benchmark) to generate its cleaned train.csv and test.csv. Preserve the original hospitalisation outcome and split. Verify release compatibility, exclusion rules, vital sign units, outlier handling and cohort counts. This repository does not generate the cohort from raw tables.
3. Confirm the export contains stay_id, outcome_hospitalization (0/1), age, gender, arrival_transport, acuity, pain, temperature, heartrate, resprate, o2sat, sbp and dbp. Numeric fields may use the triage_ prefix. Verify any differing field names against the upstream code before adapting data.py. Never substitute a new target.
4. In an approved environment with dependencies installed, run `python main.py --benchmark /secure/md1 --models lr hist mlp`. Replace /secure/md1 with the secure directory holding both files. Start with a synthetic run before using any restricted data.
5. Optional and unverified locally: install `python -m pip install -r optional.txt` in a separate environment. Follow [TabPFN's instructions](https://github.com/PriorLabs/TabPFN) for model access. Verify terms, disable external telemetry and use approved offline weights on the secure server. Never send records to a remote inference service. Test on synthetic data using `python main.py --models xgb lgbm tabpfn` first. For the comparison add `--benchmark /secure/md1 --ablations`. Large ensembles may require substantial compute.

## Reading the output

Each run produces a timestamped folder in runs/synthetic or in the secure benchmark directory under runs/benchmark. Training sizes are 500, 1,000, 5,000, 10,000 and the full pool, capped at available rows.

| File | Contents |
|---|---|
| environment.json | Versions, platform and row counts |
| metrics.csv | Per-seed AUROC, average precision as AUPRC, Brier score, calibration slope, settings and elapsed seconds |
| summary.csv | Mean and sample standard deviation across seeds |
| groups.csv | Age, recorded sex and arrival-mode counts, AUROC and maximum minus minimum valid AUROC per grouping |
| preds.csv | Benchmark mode only, one private file per configuration with stay_id and prob |

Single-class groups have undefined AUROC. Small groups may give unstable estimates. Variation across seeds does not measure uncertainty from sampling a different test cohort. Repeated patients can occur under a visit-level split.

**Keep all benchmark data, predictions, logs and subgroup outputs on the secure server.** Only publish reviewed code and permitted aggregate statistics. Browser uploads can bypass .gitignore. Never drag a working directory containing data into GitHub.

Reference: [Xie et al., Scientific Data (2022)](https://doi.org/10.1038/s41597-022-01782-9).

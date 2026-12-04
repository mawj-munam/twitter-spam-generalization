# Generalization of Twitter Spam Detection across Heterogeneous Benchmarks

> This repository accompanies a manuscript that is under review. Please cite the paper once it is published.

Code, configuration and per-account predictions for the paper

> M. Munam, E. F. Naser, R. Ogla, "Generalization of Twitter Spam Detection across Heterogeneous Benchmarks: Text-and-Metadata Deep Models versus Classical Machine Learning", submitted to the *International Journal of Intelligent Engineering and Systems* (Paper ID 20267416).

The study compares eight classical models with two deep models (BERTweet+Meta and a BiLSTM with self-attention) on three public benchmarks (Cresci Stock 2018, Cresci-2017, TwiBot-20) and on their pooled corpus, within each benchmark and in zero-shot transfer between benchmarks.

## What is in this repository

| Path | Content |
|---|---|
| `notebooks/01_main_pipeline.ipynb` | Notebook 1: feature construction (29 metadata features, 23-column neural input), source-specific imputation, split construction, TF-IDF, training of the ten models, hyperparameter search, first transfer runs, SHAP analysis |
| `notebooks/02_revision_analyses.ipynb` | Notebook 2: every analysis added in the revision (paired bootstrap, McNemar and DeLong tests, calibration, duplicate audit, 48-cell transfer grid with confidence intervals, ablations, shared-feature intervention, training seeds, a hyperparameter search for the deep models, held-out spam family, temporal split, recalibration under transfer, zero-shot language-model comparator). Its first cell maps each analysis to the section and table of the paper |
| `src/` | Helper modules imported by notebook 1 (shared-feature sweep, protocol constants) |
| `release/config.json` | Seeds, split rules, imputation, scaling, text normalization, TF-IDF settings, classifier settings, tuned-model search, deep-model training settings, library versions |
| `release/splits_hashed_ids.csv` | Partition (train / validation / test) of every account in every benchmark, with hashed account identifiers |
| `release/within_dataset_predictions.csv` | Label and predicted probability of every test account for the 40 model-benchmark pairs |
| `release/transfer_predictions.csv.gz` | Label and predicted probability of every target account for every transfer cell |
| `release/ablation_predictions.csv` | The same for the text-only, metadata-only and fused deep models |
| `release/seed_predictions.csv.gz` | The same for every training seed of the six classical configurations and the two deep models |
| `release/fitted_model_parameters.json` | Fitted settings of every stored classical model, including the tuned hyperparameters |
| `release/tuning_trial_predictions.csv.gz` | Label and predicted probability of every test account for every trial of the deep-model hyperparameter search |
| `release/llm_zero_shot_predictions.csv` | Label and probability of "Yes" from the zero-shot language model (Phi-3.5-mini-instruct) |
| `results/` | Every table and figure of the revision as CSV / PNG (file names start with the notebook cell that produced them, e.g. `A1_…` from cell `IJIES-A1`) |
| `results/earlier_runs/` | Tables from the first submission that the paper still cites (threshold re-selection, feature-cutoff sweep, SHAP importance) |

## What is not in this repository
Tweet text and raw account identifiers are **not** redistributed, in accordance with the terms of the source datasets. Account identifiers are replaced by salted hashes. The datasets are not redistributed here; they are available for research use only:

- **Cresci Stock 2018** (Cresci et al., ICWSM 2018): download from the Bot Repository, https://botometer.osome.iu.edu/bot-repository/ (notebook 1 downloads it automatically on a first run).
- **Cresci-2017** (Cresci et al., WWW Companion 2017): the full corpus is provided by its authors on request, http://mib.projects.iit.cnr.it/dataset.html (only a 100-account sample is public there).
- **TwiBot-20** (Feng et al., CIKM 2021): provided by its authors on request; the instructions are at https://github.com/BunsenFeng/TwiBot-20 (only a small sample file is public there).

## Reproducing the results

**Without the datasets.** The files in `release/` are sufficient to recompute every paired test, bootstrap interval, calibration measure and transfer cell reported in the paper: each row holds a hashed account identifier, the true label and the predicted probability.

**From the raw data.**
1. Obtain the three datasets from their authors and place them in a Google Drive folder named `thesis_spam/` (paths are set in the Configuration cell of notebook 1). Copy `src/` to `thesis_spam/src/`. The Cresci-2017 archive (`datasets_full.csv.zip`) is read from `thesis_spam/data/raw/`; adjust the path in the Configuration cell of notebook 1 if you store it elsewhere.
2. Run `notebooks/01_main_pipeline.ipynb` in Google Colab (GPU runtime for the deep models), following the run instructions in its first cell: on a first run the restore cell (`CELL 0 — AUTO-RESTORE + STATE GUARD`) is skipped; after a restart it is run first. The notebook builds the features and splits, trains the ten models and saves every result to Drive.
3. Run `notebooks/02_revision_analyses.ipynb`, starting with the cell `IJIES-S0`. It reads the outputs of notebook 1 and overwrites none of them. Every slow step saves its progress and resumes after a disconnect. Results are written to `paper_outputs/ijies_rev/`.

**What a fresh run reproduces.** Notebook 1 is the working notebook of the study, developed over several sessions. The reported results were computed from the stored checkpoints and predictions, and some stored models were fitted by earlier versions of a cell (the classical models of the three base benchmarks were fitted without class weights; `release/fitted_model_parameters.json` lists the fitted settings of every stored model, and Section 3.4 of the paper describes them). A fresh run therefore does not reproduce every stored model exactly; for the pre-declared baseline the paper measures the difference (at most 0.004 F1; Supplementary Table S5). The exact reported numbers can be recomputed from the files in `release/`.

**Text input.** Each account is represented by one text: the profile description on Cresci Stock 2018, the longest tweet on Cresci-2017 (the profile description where a sub-collection has no tweets) and the longest non-retweet tweet on TwiBot-20.

Outputs are cleared in both notebooks because some cells print tweet text. Notebook 1 keeps its checkpoint-restore cells, version labels and a few diagnostic cells; cells that belong to an earlier design and produced no reported result are marked as such, and exploratory analyses used only in the MSc thesis have been removed. The code cells of notebook 1 were also executed in order on small synthetic stand-in data to check that they run (details in its first cell); that check does not reproduce any reported number.

The primary random seed is 42; the training-seed repetitions use seeds 42, 1 and 7. The library versions of the reported run are recorded in `release/config.json`. Re-running the classical transfer sweep under different library versions changed individual cells by at most 0.035 F1 and 0.018 AUC and changed no count reported in the paper.

## Requirements

Python 3 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `optuna`, `shap`, `torch`, `transformers`, `matplotlib` (see `requirements.txt`). The notebooks were run on Google Colab.

## Contact

Mawj Munam, College of Computer Science, University of Technology, Baghdad, Iraq.

# Generalization of Twitter Spam Detection across Heterogeneous Benchmarks

> This repository accompanies a manuscript that is under review. Please cite the paper once it is published.

Code, configuration and per-account predictions for the paper

> M. Munam, E. F. Naser, R. Ogla, "Generalization of Twitter Spam Detection across Heterogeneous Benchmarks: Text-and-Metadata Deep Models versus Classical Machine Learning", submitted to the *International Journal of Intelligent Engineering and Systems* (Paper ID 20267416).

The study compares eight classical models with two deep models (BERTweet+Meta and a BiLSTM with self-attention) on three public benchmarks (Cresci Stock 2018, Cresci-2017, TwiBot-20) and on their pooled corpus, within each benchmark and in zero-shot transfer between benchmarks.

## What is in this repository

| Path | Content |
|---|---|
| `notebooks/01_main_pipeline.ipynb` | Notebook 1: feature construction (29 metadata features, 23-column neural input), source-specific imputation, split construction, TF-IDF, training of the ten models, hyperparameter search, first transfer runs, SHAP analysis |
| `notebooks/02_revision_analyses.ipynb` | Notebook 2: every analysis added in the first revision (paired bootstrap, McNemar and DeLong tests, calibration, duplicate audit, 48-cell transfer grid with confidence intervals, ablations, shared-feature intervention, training seeds, a hyperparameter search for the deep models, held-out spam family, temporal split, recalibration under transfer, zero-shot language-model comparator). Its first cell maps each analysis to the section and table of the paper |
| `notebooks/03_second_revision_analyses.ipynb` | Notebook 3: the analyses of the second revision (BiLSTM transfer models with vocabulary and scaler fitted on the source training partition; the 48 transfer cells with a paired test against the all-positive rule; SHAP importance with standardised inputs, averaged over five fits; shared-feature intervention with selection on validation accounts and evaluation on disjoint target test accounts; between-group language contrast; language model against the transfer models on the same accounts). Its first cell maps each analysis to the section and table of the paper. Its cells `IJIES-T1` and `IJIES-E1` replace the cells of the same name in notebook 2 |
| `src/` | Helper modules imported by notebook 1 (shared-feature sweep, protocol constants) |
| `release/config.json` | Seeds, split rules, imputation, scaling, text normalization, TF-IDF settings, classifier settings, tuned-model search, deep-model training settings, library versions |
| `release/splits_hashed_ids.csv` | Partition (train / validation / test) of every account in every benchmark, with hashed account identifiers |
| `release/within_dataset_predictions.csv` | Label and predicted probability of every test account for the 40 model-benchmark pairs |
| `release/transfer_predictions.csv.gz` | Label and predicted probability of every target account for every transfer cell. The BiLSTM cells of the paper are the rows marked `[source-only vocabulary and scaler]`; the rows of the first revision are kept beside them |
| `release/bilstm_sourceonly_within_predictions.csv` | The source-only BiLSTM models on their own validation and test partitions |
| `release/shared_feature_predictions.csv.gz` | Predicted probability of every target account for every arm of the shared-feature intervention (29 features; shared set from the five-fit ranking; sets selected from the stored classifiers) |
| `release/ablation_predictions.csv` | The same for the text-only, metadata-only and fused deep models |
| `release/seed_predictions.csv.gz` | The same for every training seed of the six classical configurations and the two deep models |
| `release/fitted_model_parameters.json` | Fitted settings of every stored classical model, including the tuned hyperparameters |
| `release/tuning_trial_predictions.csv.gz` | Label and predicted probability of every test account for every trial of the deep-model hyperparameter search |
| `release/llm_zero_shot_predictions.csv` | Label and probability of "Yes" from the zero-shot language model (Phi-3.5-mini-instruct) |
| `results/` | Every table and figure of the two revisions as CSV / PNG (file names start with the notebook cell that produced them, e.g. `A1_…` from cell `IJIES-A1`, `R2_…` from cell `IJIES-R2` of notebook 3). Superseded by the second revision and kept for the record: `B3_final_48_cells.csv` (replaced by `R2_final_48_cells.csv`) and `H1_*.csv` (replaced by `R3b_*.csv` and `R3d_*.csv`) |
| `results/earlier_runs/` | Tables of earlier versions, kept for the record: threshold re-selection, feature-cutoff sweep, the SHAP importance of the first submission (computed with unscaled inputs and superseded by `results/R3d_shap_*.csv`), and the recalibration table of the first revision |

## What is not in this repository
Tweet text and raw account identifiers are **not** redistributed, in accordance with the terms of the source datasets. Account identifiers are replaced by salted hashes. The datasets are not redistributed here; they are available for research use only:

- **Cresci Stock 2018** (Cresci et al., ICWSM 2018): download from the Bot Repository, https://botometer.osome.iu.edu/bot-repository/ (notebook 1 downloads it automatically on a first run).
- **Cresci-2017** (Cresci et al., WWW Companion 2017): the full corpus is provided by its authors on request, http://mib.projects.iit.cnr.it/dataset.html (only a 100-account sample is public there).
- **TwiBot-20** (Feng et al., CIKM 2021): provided by its authors on request; the instructions are at https://github.com/BunsenFeng/TwiBot-20 (only a small sample file is public there).

## Reproducing the results

**Without the datasets.** The files in `release/` are sufficient to recompute every paired test, bootstrap interval, calibration measure and transfer cell reported in the paper: each row holds the true label and the predicted probability of one account (probabilities are stored unrounded; rows follow the order of `splits_hashed_ids.csv`). Decisions at the 0.5 threshold are those returned by each model: for the classical models a probability of exactly 0.5 is labelled legitimate.

**From the raw data.**
1. Obtain the three datasets from their authors and place them in a Google Drive folder named `thesis_spam/` (paths are set in the Configuration cell of notebook 1). Copy `src/` to `thesis_spam/src/`. The Cresci-2017 archive (`datasets_full.csv.zip`) is read from `thesis_spam/data/raw/`; adjust the path in the Configuration cell of notebook 1 if you store it elsewhere.
2. Run `notebooks/01_main_pipeline.ipynb` in Google Colab (GPU runtime for the deep models), following the run instructions in its first cell: on a first run the restore cell (`CELL 0 — AUTO-RESTORE + STATE GUARD`) is skipped; after a restart it is run first. The notebook builds the features and splits, trains the ten models and saves every result to Drive.
3. Run `notebooks/02_revision_analyses.ipynb`, starting with the cell `IJIES-S0`. It reads the outputs of notebook 1 and overwrites none of them. Every slow step saves its progress and resumes after a disconnect. Results are written to `paper_outputs/ijies_rev/`.
4. Run `notebooks/03_second_revision_analyses.ipynb` from top to bottom (GPU runtime for `IJIES-R1`). It reads the outputs of notebooks 1 and 2 and writes to the same folder; its last cell writes the files of `release/`.

**What a fresh run reproduces.** Notebook 1 is the working notebook of the study, developed over several sessions. The reported results were computed from the stored checkpoints and predictions, and some stored models were fitted by earlier versions of a cell (the classical models of the three base benchmarks were fitted without class weights; `release/fitted_model_parameters.json` lists the fitted settings of every stored model, and Section 3.4 of the paper describes them). A fresh run therefore does not reproduce every stored model exactly; for the pre-declared baseline the paper measures the difference (at most 0.004 F1; Supplementary Table S5). The stored classical models of Cresci-2017 give zero weight to `listed_count` and `favourites_count`, which the final feature table populates; a fresh run of notebook 1 refits them on the final table, and the refits differ from the reported values by at most 0.009 F1 (Supplementary Table S5b; `results/R6_cresci2017_checkpoint_check.csv`). The exact reported numbers can be recomputed from the files in `release/`.

**Text input.** Each account is represented by one text: the profile description on Cresci Stock 2018, the longest tweet on Cresci-2017 (the profile description where a sub-collection has no tweets) and the longest non-retweet tweet on TwiBot-20.

Outputs are cleared in notebooks 1 and 2 because some cells print tweet text; notebook 3 keeps its printed tables, none of which contains tweet text or account identifiers. Notebook 1 keeps its checkpoint-restore cells, version labels and a few diagnostic cells; cells that belong to an earlier design and produced no reported result are marked as such, and exploratory analyses used only in the MSc thesis have been removed. The code cells of notebook 1 were also executed in order on small synthetic stand-in data to check that they run (details in its first cell); that check does not reproduce any reported number.

The primary random seed is 42; the training-seed repetitions use seeds 42, 1 and 7. The library versions of the reported run are recorded in `release/config.json`. Re-running the classical transfer sweep under different library versions changed individual cells by at most 0.035 F1 and 0.018 AUC and changed no count reported in the paper.

## Requirements

Python 3 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `optuna`, `shap`, `torch`, `transformers`, `matplotlib` (see `requirements.txt`). The notebooks were run on Google Colab.

## Contact

Mawj Munam, College of Computer Science, University of Technology, Baghdad, Iraq.

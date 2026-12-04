# =============================================================================
# config.py — protocol constants of the main pipeline, in one place.
# =============================================================================

DATASETS = ['Cresci Stock 2018', 'Cresci-2017', 'TwiBot-20', 'Combined']
TRANSFER_DATASETS = ['Cresci Stock 2018', 'Cresci-2017', 'TwiBot-20']
TRANSFER_MODELS = ['LightGBM (default)', 'Random Forest']

SEED = 42
SEEDS_MULTI = [42, 7, 123, 2024, 31337]

# Bootstrap CI (canonical definition: point estimate + percentile interval)
N_BOOT = 1000
BOOT_SEED = 42

# Shared-feature construction
M_PRIMARY = 10          # rank-aggregation top-M  -> FEATURES_SHARED_PRIMARY
K_STRICT = 15           # top-K intersection      -> FEATURES_SHARED_STRICT (7 feats)

# Sweep over the SHAP cutoff depth
SWEEP_DEPTHS = range(5, 30)
SWEEP_N_CTRL = 25       # per-size random draws for the curve
FINAL_N_CTRL = 100      # draws at the fixed operating point

# ---------------------------------------------------------------------------
# THRESHOLD PROTOCOL. '0.5' = default decision threshold (used for Table 5);
# 'frozen' = max-F1 threshold selected on source validation, frozen for target.
# AUC-based results are unaffected either way.
THRESHOLD_PROTOCOL = '0.5'
# ---------------------------------------------------------------------------

# Operating point of the shared-feature sweep (fixed 17 Aug 2026).
LOCKED_DEPTH = 15   # top-D SHAP cutoff per dataset
LOCKED_K = 7        # resulting intersection size

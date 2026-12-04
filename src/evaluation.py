# =============================================================================
# evaluation.py — bootstrap confidence interval of F1.
# Reported centre = point estimate f1_score(yt, yp); interval = 2.5/97.5
# percentile of N_BOOT resamples, degenerate resamples kept.
# =============================================================================
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import N_BOOT, BOOT_SEED

BILSTM_CANON = 'DeepBiLSTM-SelfAttn'
BILSTM_ALIASES = ['DeepBiLSTM-SelfAttn (pretrained)',
                  'DeepBiLSTM-SelfAttn (from scratch)']


def bootstrap_f1(yt, yp, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(yt), np.asarray(yp)
    n = len(yt)
    f1s = np.array([f1_score(yt[i], yp[i], zero_division=0)
                    for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return (f1_score(yt, yp, zero_division=0),
            float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5)))


def build_ci_table(preds_view, all_results):
    """preds_view: output of checkpoints.preds_main_track(PREDS).
    Returns (ci_df, gate_ok, mismatch_df)."""
    rows = []
    for (ds, mod), pt in preds_view.items():
        if pt is None or len(pt) < 2:
            continue
        if mod == BILSTM_ALIASES[0]:      # drop the legacy 'pretrained' alias
            continue
        name = BILSTM_CANON if mod in BILSTM_ALIASES else mod
        f1, lo, hi = bootstrap_f1(pt[0], pt[1])
        rows.append({'Dataset': ds, 'Model': name, 'F1': round(f1, 4),
                     'F1_lo95': round(lo, 4), 'F1_hi95': round(hi, 4),
                     'CI_width': round(hi - lo, 4)})
    ci_df = (pd.DataFrame(rows).drop_duplicates(['Dataset', 'Model'])
             .sort_values(['Dataset', 'F1'], ascending=[True, False])
             .reset_index(drop=True))

    rdf = pd.DataFrame(all_results)
    main = rdf[rdf['Type'].isin(['ML', 'DL', 'BerTweet'])]
    chk = ci_df.merge(main[['Dataset', 'Model', 'F1']]
                      .rename(columns={'F1': 'F1_results'}),
                      on=['Dataset', 'Model'], how='left')
    bad = chk[chk['F1_results'].notna()
              & ((chk['F1'] - chk['F1_results']).abs() > 0.0005)]
    return ci_df, bad.empty, bad

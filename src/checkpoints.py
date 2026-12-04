# =============================================================================
# checkpoints.py — consistency checks for the stored predictions.
# audit_preds verifies that every stored prediction set reproduces the F1
# recorded in its results row; preds_main_track selects the headline models.
# =============================================================================
import pandas as pd
from sklearn.metrics import f1_score

TRACK_SUFFIX = {'ML': '', 'ML-MetaOnly': ' [meta-only]', 'ML-23feat': ' [23feat]'}


def preds_main_track(PREDS):
    """Headline track only: 29-feature ML + DL + BerTweet."""
    return {k: v for k, v in PREDS.items()
            if '[meta-only]' not in k[1] and '[23feat]' not in k[1]}


def audit_preds(ALL_RESULTS, PREDS, tol=1e-6, verbose=True):
    """Every PREDS entry must reproduce the F1 stored in its results row.
    Returns a DataFrame of mismatches (empty == PASS)."""
    rdf = pd.DataFrame(ALL_RESULTS)
    bad, missing, ok = [], [], 0
    for _, r in rdf.iterrows():
        name = ('BerTweet+Meta' if r['Type'] == 'BerTweet'
                else r['Model'] + TRACK_SUFFIX.get(r['Type'], ''))
        key = (r['Dataset'], name)
        if key not in PREDS:
            missing.append(key); continue
        yt, yp, _ = PREDS[key]
        got = f1_score(yt, yp, zero_division=0)
        if abs(got - float(r['F1'])) > tol:
            bad.append({'Dataset': r['Dataset'], 'Model': r['Model'],
                        'Type': r['Type'], 'F1_stored': round(float(r['F1']), 4),
                        'F1_from_PREDS': round(got, 4)})
        else:
            ok += 1
    if verbose:
        print(f"audit: checked {len(rdf)} | ok {ok} | missing {len(missing)} "
              f"| MISMATCHED {len(bad)}"
              + ("  -> PASS" if not bad and not missing else ""))
    return pd.DataFrame(bad)

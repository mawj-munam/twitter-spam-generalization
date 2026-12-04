# =============================================================================
# transfer_sweep.py — shared-feature sweep with size-matched random controls
#
# Called from notebook 1 as:
#     sweep_df, ctrl_df = transfer_sweep.run_k_sweep(globals())
#
# Design:
#   - For each depth D, the candidate set is the INTERSECTION of every
#     benchmark's top-D SHAP features (same definition as FEATURES_SHARED_STRICT,
#     which is the D=15 point of this sweep -> 7 features).
#   - Identical intersections at neighbouring depths are deduplicated; each
#     unique set runs the full transfer matrix once.
#   - Controls: for every distinct intersection SIZE k, n_ctrl random size-k
#     subsets of the 29 features. RNG is seeded per (k, draw) so extending
#     n_ctrl later REUSES earlier draws (and their engine checkpoints).
#   - Headline metric is AUC-ROC (threshold-free). F1 columns are carried
#     through from the engine but not used for the verdict.
#
# Everything runs through ctx['run_transfer_track'], so every (depth, draw) is
# checkpointed by the engine and the sweep is resumable after a disconnect.
# =============================================================================
import numpy as np
import pandas as pd


REQUIRED = ['run_transfer_track', 'shap_df', 'META_FEATURES_29',
            'TRANSFER_MODELS', 'TRANSFER_DATASETS', '_SEED']


def _ctx_check(ctx):
    missing = [r for r in REQUIRED if r not in ctx]
    if missing:
        raise RuntimeError(
            f"Missing from notebook session: {missing}. Run the v15-X1 TRANSFER "
            f"ENGINE cell and the v15-X2 shared-feature cell first.")


def _intersection_at_depth(shap_df, depth, mean_rank):
    tops = [set(shap_df[c].sort_values(ascending=False).head(depth).index)
            for c in shap_df.columns]
    feats = set.intersection(*tops)
    return sorted(feats, key=lambda f: mean_rank[f])


def _summarise(rows, meta29, label, extra):
    """Per-cell rows -> one summary line. Below-chance counted over ALL
    (pair x model) cells; dAUC is paired against meta29 on the same cells."""
    df = pd.DataFrame(rows)
    m = df.merge(meta29[['Train', 'Test', 'Model', 'AUC-ROC']]
                 .rename(columns={'AUC-ROC': 'AUC_meta29'}),
                 on=['Train', 'Test', 'Model'], how='inner')
    out = {'label': label,
           'n_cells': len(m),
           'mean_AUC': m['AUC-ROC'].mean(),
           'below_chance': int((m['AUC-ROC'] < 0.5).sum()),
           'mean_dAUC_vs_meta29': (m['AUC-ROC'] - m['AUC_meta29']).mean()}
    for mn, g in m.groupby('Model'):
        out[f'mean_AUC[{mn}]'] = g['AUC-ROC'].mean()
    out.update(extra)
    return out


def _meta29_baseline(ctx):
    tdf = ctx.get('transfer_v15_df')
    if tdf is not None and 'meta29' in set(tdf.get('Track', [])):
        return tdf[tdf['Track'] == 'meta29'].copy()
    return pd.DataFrame(ctx['run_transfer_track']('meta29', ctx['META_FEATURES_29']))


def run_k_sweep(ctx, depths=range(5, 30), n_ctrl=25, min_features=3):
    _ctx_check(ctx)
    run_track = ctx['run_transfer_track']
    shap_df = ctx['shap_df']
    feats29 = list(ctx['META_FEATURES_29'])
    seed = int(ctx['_SEED'])

    ranks = shap_df.rank(ascending=False)
    mean_rank = ranks.mean(axis=1)

    meta29 = _meta29_baseline(ctx)
    base = _summarise(meta29.to_dict('records'), meta29, 'meta29 (all 29)',
                      {'depth': np.nan, 'k': 29, 'kind': 'baseline', 'features': ''})

    # ---- unique intersection sets across the depth range ---------------------
    seen, sets = {}, []
    for D in depths:
        f = _intersection_at_depth(shap_df, D, mean_rank)
        if len(f) < min_features:
            print(f"D={D:>2}: intersection has {len(f)} features (<{min_features}) — skipped")
            continue
        key = frozenset(f)
        if key in seen:
            seen[key]['depth_hi'] = D
            continue
        seen[key] = {'depth_lo': D, 'depth_hi': D}
        sets.append((D, f))
    print(f"\n{len(sets)} unique intersection sets over depths "
          f"{min(depths)}..{max(depths)}\n")

    # ---- run each unique set -------------------------------------------------
    summary, all_cells = [base], []
    for D, f in sets:
        span = seen[frozenset(f)]
        rows = run_track(f'sweepD{D:02d}', f)
        all_cells += rows
        lab = f"D={span['depth_lo']}" + \
              (f"-{span['depth_hi']}" if span['depth_hi'] != span['depth_lo'] else '')
        s = _summarise(rows, meta29, f'shared {lab} (k={len(f)})',
                       {'depth': D, 'k': len(f), 'kind': 'shared',
                        'features': '|'.join(f)})
        summary.append(s)
        print(f"  {s['label']:<26} meanAUC={s['mean_AUC']:.3f}  "
              f"below-chance={s['below_chance']}/{s['n_cells']}  "
              f"dAUC={s['mean_dAUC_vs_meta29']:+.3f}")

    # ---- size-matched random controls ---------------------------------------
    ctrl_rows = []
    for k in sorted({len(f) for _, f in sets}):
        for i in range(n_ctrl):
            rng = np.random.default_rng([seed, k, i])
            f = sorted(rng.choice(feats29, k, replace=False).tolist())
            rows = run_track(f'randK{k:02d}_{i:03d}', f)
            c = _summarise(rows, meta29, f'randK{k}_{i}',
                           {'depth': np.nan, 'k': k, 'kind': 'random', 'draw': i,
                            'features': '|'.join(f)})
            ctrl_rows.append(c)
        got = [c['mean_AUC'] for c in ctrl_rows if c['k'] == k]
        print(f"  controls k={k}: n={len(got)}  "
              f"mean={np.mean(got):.3f}  [{np.percentile(got, 5):.3f}, "
              f"{np.percentile(got, 95):.3f}] (5-95 pct)")

    sweep_df = pd.DataFrame(summary)
    ctrl_df = pd.DataFrame(ctrl_rows)

    # ---- empirical p per shared set vs its size-matched controls -------------
    ps = []
    for _, r in sweep_df[sweep_df['kind'] == 'shared'].iterrows():
        rand = ctrl_df[ctrl_df['k'] == r['k']]['mean_AUC'].values
        if len(rand) == 0:
            ps.append(np.nan); continue
        # one-sided, add-one corrected: P(random >= shared)
        ps.append((float((rand >= r['mean_AUC']).sum()) + 1) / (len(rand) + 1))
    sweep_df.loc[sweep_df['kind'] == 'shared', 'p_vs_random'] = ps

    sweep_df.to_csv('k_sweep_results.csv', index=False)
    ctrl_df.to_csv('k_sweep_controls.csv', index=False)
    pd.DataFrame(all_cells).to_csv('k_sweep_cells.csv', index=False)
    _plot(sweep_df, ctrl_df)

    print('\n' + '=' * 74)
    print(sweep_df[[c for c in ['label', 'k', 'mean_AUC', 'below_chance',
                                'mean_dAUC_vs_meta29', 'p_vs_random']
                    if c in sweep_df]].round(4).to_string(index=False))
    print('=' * 74)
    print("Saved: k_sweep_results.csv, k_sweep_controls.csv, k_sweep_cells.csv, "
          "k_sweep_curve.png")
    print("Next: pick the operating depth from the curve, then run "
          "finalize_control(globals(), depth=<D>, n=100) for the exact p.")
    return sweep_df, ctrl_df


def finalize_control(ctx, depth, n=100):
    """Extend the random control at the chosen depth's size to n draws
    (reuses the sweep's draws via identical per-(k, i) RNG seeding and the
    engine's checkpoints), add the size-matched maximally-DIVERGENT set, and
    print the exact one-sided p."""
    _ctx_check(ctx)
    run_track = ctx['run_transfer_track']
    shap_df = ctx['shap_df']
    feats29 = list(ctx['META_FEATURES_29'])
    seed = int(ctx['_SEED'])

    ranks = shap_df.rank(ascending=False)
    mean_rank = ranks.mean(axis=1)
    shared = _intersection_at_depth(shap_df, depth, mean_rank)
    k = len(shared)
    if k < 3:
        raise ValueError(
            f"depth={depth} yields only {k} shared feature(s) — pick a depth "
            f"whose intersection has >=3 features (see k_sweep_results.csv).")
    meta29 = _meta29_baseline(ctx)

    s = _summarise(run_track(f'sweepD{depth:02d}', shared), meta29, 'shared', {})
    rand = []
    for i in range(n):
        rng = np.random.default_rng([seed, k, i])
        f = sorted(rng.choice(feats29, k, replace=False).tolist())
        rand.append(_summarise(run_track(f'randK{k:02d}_{i:03d}', f),
                               meta29, f'r{i}', {})['mean_AUC'])
    rand = np.array(rand)

    spread = (ranks.max(axis=1) - ranks.min(axis=1)).sort_values(ascending=False)
    diverg = list(spread.head(k).index)
    d = _summarise(run_track(f'metaDivergentK{k:02d}', diverg), meta29, 'divergent', {})

    p_shared = (float((rand >= s['mean_AUC']).sum()) + 1) / (n + 1)
    p_diverg = (float((rand <= d['mean_AUC']).sum()) + 1) / (n + 1)
    z = (s['mean_AUC'] - rand.mean()) / rand.std(ddof=1)

    print('=' * 74)
    print(f"FINAL CONTROL  depth={depth}  k={k}  n_random={n}")
    print('=' * 74)
    print(f"shared    meanAUC={s['mean_AUC']:.4f}  below-chance={s['below_chance']}"
          f"/{s['n_cells']}  dAUC={s['mean_dAUC_vs_meta29']:+.4f}")
    print(f"random    mean={rand.mean():.4f}  sd={rand.std(ddof=1):.4f}  "
          f"[{np.percentile(rand, 2.5):.4f}, {np.percentile(rand, 97.5):.4f}]")
    print(f"divergent meanAUC={d['mean_AUC']:.4f}")
    print(f"\nP(random >= shared)  = {p_shared:.4f}   (one-sided, add-one)")
    print(f"P(random <= diverg.) = {p_diverg:.4f}")
    print(f"z(shared vs random)  = {z:+.2f}")
    print("\nDirectional prediction if sharedness is operative: "
          "divergent < random < shared.")
    return {'shared': s, 'rand': rand, 'divergent': d,
            'p_shared': p_shared, 'p_divergent': p_diverg, 'z': z}


def _plot(sweep_df, ctrl_df):
    import matplotlib.pyplot as plt
    sh = sweep_df[sweep_df['kind'] == 'shared'].sort_values('depth')
    base = sweep_df[sweep_df['kind'] == 'baseline']['mean_AUC'].iloc[0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})
    for k, g in ctrl_df.groupby('k'):
        d = sh[sh['k'] == k]['depth']
        if len(d) == 0:
            continue
        for x in d:
            ax1.errorbar(x, g['mean_AUC'].mean(),
                         yerr=[[g['mean_AUC'].mean() - np.percentile(g['mean_AUC'], 5)],
                               [np.percentile(g['mean_AUC'], 95) - g['mean_AUC'].mean()]],
                         fmt='s', color='0.6', capsize=4, markersize=5, zorder=1)
    ax1.plot(sh['depth'], sh['mean_AUC'], 'o-', color='#1f77b4', zorder=3,
             label='shared intersection')
    ax1.axhline(base, ls='--', color='#d62728', lw=1, label='meta29 (all 29)')
    ax1.axhline(0.5, ls=':', color='k', lw=1)
    for _, r in sh.iterrows():
        ax1.annotate(f"k={int(r['k'])}", (r['depth'], r['mean_AUC']),
                     textcoords='offset points', xytext=(0, 9), ha='center',
                     fontsize=8)
    ax1.set_ylabel('mean transfer AUC-ROC')
    ax1.legend(loc='lower right')
    ax1.set_title('K sweep: shared-intersection depth vs transfer AUC '
                  '(grey = size-matched random, 5-95 pct)')

    ax2.bar(sh['depth'], sh['below_chance'], color='#1f77b4', width=0.7)
    ax2.set_ylabel('below-chance cells')
    ax2.set_xlabel('intersection depth D (top-D per dataset)')
    plt.tight_layout()
    plt.savefig('k_sweep_curve.png', dpi=200, bbox_inches='tight')
    try:
        plt.savefig('/content/drive/MyDrive/thesis_spam/paper_outputs/'
                    'k_sweep_curve.png', dpi=200, bbox_inches='tight')
    except Exception:
        pass
    plt.show()

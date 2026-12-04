'''
Across-run analysis for the attention-collapse hypothesis (Evaluator_H0).

Runs the three registered tests as written, plus checks that fix known gaps:
  consistency : Holm within model; init-averaged slopes with a 90% CI; error ratio by n
  identification : relative spread of the attention route (R_attn alone can mislead)
  heads : init-averaged replicates, Holm across all ANOVAs, effect size
and a per-condition scorecard with thresholds you set before looking at results.
'''
import numpy as np
import pandas as pd
from scipy import stats
from src.evaluators import Evaluator_H0

META = ['data_seed', 'init_seed', 'ar_type', 'n_samples', 'model', 'n_heads']
GROUP = ['ar_type', 'model', 'n_heads']


def load(log_path, out_dir):
    df = pd.read_json(log_path, lines=True)
    runs = [({c: r[c] for c in META}, dict(np.load(f"{out_dir}/{r['run_id']}.npz")))
            for _, r in df.iterrows()]
    return df, runs


def _holm_within(out, col, by='model'):
    adj = pd.Series(np.nan, index=out.index)
    for _, g in out.groupby(by):
        adj[g.index] = Evaluator_H0._holm(g[col].values)
    return adj


# ---------------------------------------------------------------------- #
# Condition 1 and 4: collapse and rate
# ---------------------------------------------------------------------- #
def consistency(df, margin=0.1, level=0.90):
    # (a) registered test, init seed 0, Holm within each model
    reg = Evaluator_H0.consistency_test(df[df.init_seed == 0], margin=margin)
    reg['p_diff_holm_model'] = _holm_within(reg, 'p_diff')
    reg['p_tost_holm_model'] = _holm_within(reg, 'p_tost')

    # (b) robustness: average log err over init seeds, slope per data seed, CI on d
    d = df.assign(log_m=np.log(df.err_total), log_o=np.log(df.err_ols))
    d = d.groupby(GROUP + ['data_seed', 'n_samples'])[['log_m', 'log_o']].mean().reset_index()
    rows = []
    for keys, g in d.groupby(GROUP):
        diffs = []
        for _, s in g.groupby('data_seed'):
            x = np.log(s.n_samples.values)
            diffs.append(np.polyfit(x, s['log_m'], 1)[0] - np.polyfit(x, s['log_o'], 1)[0])
        diffs = np.array(diffs)
        k = len(diffs)
        se = diffs.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
        t = stats.t.ppf(0.5 + level / 2, k - 1) if k > 1 else np.nan
        lo, hi = diffs.mean() - t * se, diffs.mean() + t * se
        rows.append({**dict(zip(GROUP, keys)), 'n_seeds': k,
                     'slope_diff': diffs.mean(), 'ci_lo': lo, 'ci_hi': hi,
                     'equivalent': bool(lo > -margin and hi < margin)})
    ci = pd.DataFrame(rows)

    # (c) floor check: geometric-mean error ratio at each n, and its trend in n
    r = df.assign(log_ratio=np.log(df.err_total / df.err_ols))
    by_n = r.groupby(GROUP + ['n_samples'])['log_ratio'].mean().apply(np.exp).unstack('n_samples')
    trend = r.groupby(GROUP).apply(
        lambda g: np.polyfit(np.log(g['n_samples']), g['log_ratio'], 1)[0]).rename('ratio_trend')
    ratio = by_n.join(trend).reset_index()
    return reg, ci, ratio


# ---------------------------------------------------------------------- #
# Condition 3: non-identification
# ---------------------------------------------------------------------- #
def identification(runs):
    ident = Evaluator_H0.identification_test(runs)
    keys = ['data_seed', 'ar_type', 'n_samples', 'model', 'n_heads']
    groups = {}
    for meta, arr in runs:
        groups.setdefault(tuple(meta[c] for c in keys), []).append(arr['attention'])
    extra = []
    for key, atts in groups.items():
        if len(atts) < 2:
            continue
        att = np.stack(atts)                                # (seeds, T)
        mean = att.mean(0)
        rms = np.sqrt(np.mean(mean ** 2))
        level = att.mean(1)                                 # mean-pooling level per seed
        extra.append({**dict(zip(keys, key)),
                      # spread of the attention route relative to its own size:
                      # small = reproducible route, even when R_attn is large
                      'rel_sd_attn': att.std(0, ddof=1).mean() / rms if rms > 0 else np.nan,
                      'level_cv': level.std(ddof=1) / abs(level.mean())
                                  if level.mean() != 0 else np.nan,
                      'level_sign_flip': bool((np.sign(level) != np.sign(level[0])).any())})
    ident = ident.merge(pd.DataFrame(extra), on=keys, how='left')
    cols = ['R_attn', 'R_head', 'rel_sd_attn', 'level_cv', 'attn_cos_across_seeds']
    summary = (ident.groupby(['model', 'n_heads', 'ar_type', 'n_samples'])
               .agg(**{c: (c, 'median') for c in cols},
                    sign_flip_frac=('level_sign_flip', 'mean'))
               .reset_index())
    return ident, summary


# ---------------------------------------------------------------------- #
# Heads
# ---------------------------------------------------------------------- #
def heads(df, metrics=('mse_gap', 'err_total', 'jac_spread', 'attn_norm_ratio',
                       'attn_flat', 'entropy_ratio')):
    a1 = df[df.model == 'A1']
    avg = (a1.groupby(['ar_type', 'n_samples', 'n_heads', 'data_seed'])[list(metrics)]
           .mean().reset_index())
    out = Evaluator_H0.heads_test(avg, metrics=metrics)
    out['p_holm'] = Evaluator_H0._holm(out.p_anova.values)
    mcols = [c for c in out.columns if c.startswith('mean_h')]
    m = out[mcols]
    out['rel_range'] = (m.max(1) - m.min(1)) / m.abs().mean(1)
    return out


# ---------------------------------------------------------------------- #
# Per-condition scorecard at the largest n
# ---------------------------------------------------------------------- #
DEFAULT_THRESHOLDS = {
    'ratio_max': 1.5,        # err_total / err_ols at max n
    'jac_spread_max': 0.05,
    'lin_r2_min': 0.99,
    'attn_share_min': 0.10,
    'comp_ratio_min': 3.0,
    'R_attn_min': 3.0,
    'rel_sd_attn_min': 0.25,
    'alpha': 0.05,
    'mse_gap_max': 1e-3,
}


def scorecard(df, ratio, ident_summary, heads_out, thr=DEFAULT_THRESHOLDS):
    nmax = df.n_samples.max()
    a1 = df[(df.model == 'A1') & (df.n_samples == nmax)]
    med = a1.groupby(['n_heads', 'ar_type'])[
        ['jac_spread', 'lin_r2', 'mse_gap', 'attn_share', 'attn_cos_rho',
         'attn_flat', 'entropy_ratio', 'score_share', 'comp_ratio']].median()
    rat = ratio[ratio.model == 'A1'].set_index(['n_heads', 'ar_type'])[nmax].rename('ratio')
    idm = (ident_summary[(ident_summary.model == 'A1') & (ident_summary.n_samples == nmax)]
           .set_index(['n_heads', 'ar_type'])[['R_attn', 'rel_sd_attn', 'sign_flip_frac']])
    card = med.join(rat).join(idm)
    card['collapse'] = ((card.jac_spread < thr['jac_spread_max'])
                        & (card.lin_r2 > thr['lin_r2_min'])
                        & (card.mse_gap.abs() < thr['mse_gap_max']))
    card['efficient'] = card.ratio < thr['ratio_max']
    card['compensation'] = ((card.attn_share > thr['attn_share_min'])
                            & (card.comp_ratio > thr['comp_ratio_min']))
    card['non_identified'] = ((card.R_attn > thr['R_attn_min'])
                              & (card.rel_sd_attn > thr['rel_sd_attn_min']))
    h = heads_out[heads_out.n_samples == nmax].groupby('ar_type').p_holm.min()
    card = card.join(h.rename('heads_min_p_holm'), on='ar_type')
    card['no_head_effect'] = card.heads_min_p_holm > thr['alpha']
    return card.reset_index()
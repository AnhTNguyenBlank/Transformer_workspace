from src.models import *
import numpy as np

import pandas as pd
import tensorflow as tf
from scipy import stats


class Evaluator_H0():
    '''
    Evaluate one trained TSEncoder (A0 / A1 / A1-h) against the true AR coefficients.
 
    Claim being tested: the attention fails (its contribution to the forecast puts
    weight on the wrong lags) and the head compensates, so the model collapses into a
    linear map carried by the head.
 
    Route decomposition (N = 1, first horizon step)
    -----------------------------------------------
    y_hat = W_S'(X + Attn(X)) + b                       (A1; for A0 the X term is absent)
 
    d y_hat / dX = W_S'  +  W_S' J_A(X),    J_A = d Attn(X) / dX
                   -----     -----------
                   residual   attention route
                   route
 
    Averaged over test windows:
        total      beta = mean_X d y_hat / dX
        residual   W_S                       (head kernel; 0 for A0)
        attention  a    = beta - residual    (= W_S' mean J_A)
 
    The attention route splits further, with Attn(X) = sum_m w_m A^(m)(X) X + const and
    w_m = W_V^(m) W_O^(m) (a scalar per head when N = 1):
        value part = W_S' sum_m w_m mean(A^(m))     where the attention puts weight
        score part = a - value part                 how the weights move with X
 
    Conventions
    -----------
    Every coefficient vector is returned in LAG ORDER: index 0 = lag 1 (x_T),
    index T-1 = lag T (x_1), matching rho[0] = lag 1. Univariate only (N = 1);
    the forecast used is the first horizon step (S index 0).
 
    Parameters
    ----------
    model      : trained TSEncoder with model_type in {'A0', 'A1', 'A1-h'} and one layer.
    rho        : np.ndarray (p,), true AR coefficients; zero-padded to length T if p < T.
    X_train    : (n_train, T, 1), used for the OLS reference.
    Y_train    : (n_train, S, 1).
    X_test     : (n_test, T, 1), used for MSE, linearity, Jacobian and attention.
    Y_test     : (n_test, S, 1).
    batch_size : int, default 4096, batch size for Jacobian / attention passes.
    max_eval   : int or None, default 20000, cap on test windows used for the
                 Jacobian and attention averages; None = all.
    '''
    def __init__(self, model, rho, X_train, Y_train, X_test, Y_test,
                 batch_size=4096, max_eval=20000):
        if X_train.shape[2] != 1:
            raise NotImplementedError("Univariate only (N = 1).")
        if len(model.layers_) != 1:
            raise NotImplementedError("Single encoder layer only.")
        self.model = model
        self.layer = model.layers_[0]
        self.model_type = getattr(self.layer, 'model_type', None)
        if self.model_type not in ('A0', 'A1', 'A1-h'):
            raise NotImplementedError(
                "Route decomposition needs y_hat = W_S'(X + Attn(X)) or W_S' Attn(X); "
                "the FFN block (model_type=None) is not supported.")
        self.has_residual = self.model_type != 'A0'
 
        self.X_train, self.Y_train = X_train, Y_train
        self.X_test, self.Y_test = X_test, Y_test
        self.T = X_train.shape[1]
        self.batch_size = batch_size
 
        rho = np.asarray(rho, dtype=float).ravel()
        self.rho = np.pad(rho, (0, max(0, self.T - len(rho))))[:self.T]
 
        n_eval = len(X_test) if max_eval is None else min(max_eval, len(X_test))
        self.X_eval = X_test[:n_eval]
 
    # ------------------------------------------------------------------ #
    # References
    # ------------------------------------------------------------------ #
    def ols(self):
        '''
        OLS of y_{T+1} on (x_1..x_T) with intercept, fitted on the training windows.
 
        Returns
        -------
        coef : (T,) lag order.
        mse  : float, test MSE of the OLS predictor.
        '''
        Xtr = self.X_train[:, :, 0].astype(np.float64)
        ytr = self.Y_train[:, 0, 0].astype(np.float64)
        w, *_ = np.linalg.lstsq(np.c_[np.ones(len(Xtr)), Xtr], ytr, rcond=None)
        Xte = self.X_test[:, :, 0].astype(np.float64)
        mse = float(np.mean((self.Y_test[:, 0, 0] - (w[0] + Xte @ w[1:])) ** 2))
        return w[1:][::-1], mse
 
    # ------------------------------------------------------------------ #
    # Model quantities
    # ------------------------------------------------------------------ #
    def predict(self, X):
        '''First horizon step of the model forecast, (n,).'''
        y = self.model.predict(X, batch_size=self.batch_size, verbose=0)
        return y[:, 0, 0].astype(np.float64)
 
    def head_weights(self):
        '''
        Head kernel column for the first horizon step: the W_S in y_hat = W_S' Z + b.
        model.head is Dense(S*N) on Flatten(Z); its kernel is (T*N, S*N), so for N = 1
        column 0 is a length-T vector in time order. Reversed here to lag order.
 
        Returns
        -------
        W : (T,) lag order.
        '''
        return self.model.head.kernel.numpy()[:, 0][::-1].astype(np.float64)
 
    def jacobian(self):
        '''
        Per-window total coefficients d y_hat / d x_{T+1-k}. Windows are independent
        (no batch statistics, dropout off), so the gradient of the summed output
        equals the per-window gradient.
 
        Returns
        -------
        J : (n_eval, T) lag order.
        '''
        out = []
        for i in range(0, len(self.X_eval), self.batch_size):
            X = tf.convert_to_tensor(self.X_eval[i:i + self.batch_size])
            with tf.GradientTape() as tape:
                tape.watch(X)
                y = self.model(X, training=False)[:, 0, 0]
            out.append(tape.gradient(y, X).numpy()[:, ::-1, 0])
        return np.concatenate(out, axis=0).astype(np.float64)
 
    def value_scales(self):
        '''
        Per-head value scale w_m = W_V^(m) . W_O^(m) (scalar when N = 1).
        Keras kernels: value (N, h, d_v), output (h, d_v, N).
 
        Returns
        -------
        w : (h,)
        '''
        mha = self.layer.multihead_attention
        Wv = mha._value_dense.kernel.numpy()[0]          # (h, d_v)
        Wo = mha._output_dense.kernel.numpy()[:, :, 0]   # (h, d_v)
        return (Wv * Wo).sum(-1).astype(np.float64)
 
    def attention_mean(self):
        '''
        Mean softmax attention matrix per head over the evaluation windows, and the
        mean row entropy relative to log T (1 = uniform). Accumulated batch by batch
        so the full (n, h, T, T) array is never stored.
 
        Returns
        -------
        A_bar         : (h, T, T), time order (row = query position, col = key position).
        entropy_ratio : float.
        '''
        mha = self.layer.multihead_attention
        A_sum, H_sum, n = None, 0.0, 0
        for i in range(0, len(self.X_eval), self.batch_size):
            X = tf.convert_to_tensor(self.X_eval[i:i + self.batch_size])
            _, A = mha(query=X, value=X, key=X,
                       return_attention_scores=True, training=False)
            A = A.numpy().astype(np.float64)                     # (b, h, T, T)
            A_sum = A.sum(0) if A_sum is None else A_sum + A.sum(0)
            H_sum += float(-(A * np.log(A + 1e-12)).sum(-1).mean(axis=(1, 2)).sum())
            n += len(A)
        return A_sum / n, H_sum / n / np.log(self.T)
 
    def linearity_r2(self):
        '''
        R^2 of regressing the model's own test predictions on X (with intercept).
        1 means y_hat is exactly linear in X.
        '''
        X = self.X_test[:, :, 0].astype(np.float64)
        y = self.predict(self.X_test)
        A = np.c_[np.ones(len(X)), X]
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ w
        return float(1 - resid.var() / y.var()) if y.var() > 0 else np.nan
 
    # ------------------------------------------------------------------ #
    # Route decomposition
    # ------------------------------------------------------------------ #
    def decompose(self, J):
        '''
        Split the mean Jacobian into residual, attention, value and score routes.
 
        Parameters
        ----------
        J : (n_eval, T) per-window Jacobian, lag order.
 
        Returns
        -------
        dict of (T,) lag-order vectors: total, residual, attention, value, score,
        plus 'head' (the raw head weights, also defined for A0) and A_bar, w.
        '''
        W = self.head_weights()                              # lag order
        total = J.mean(axis=0)
        residual = W if self.has_residual else np.zeros_like(W)
        attention = total - residual
 
        A_bar, entropy_ratio = self.attention_mean()        # (h, T, T) time order
        w = self.value_scales()
        W_time = W[::-1]                                    # head in time order
        value = (W_time @ np.einsum('m,mij->ij', w, A_bar))[::-1]   # W_S' sum_m w_m A_bar, lag order
        score = attention - value
        return {'total': total, 'residual': residual, 'attention': attention,
                'value': value, 'score': score, 'head': W,
                'A_bar': A_bar, 'w': w, 'entropy_ratio': entropy_ratio}
 
    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan
 
    @staticmethod
    def _ratio(a, b):
        nb = np.linalg.norm(b)
        return float(np.linalg.norm(a) / nb) if nb > 0 else np.nan
 
    def _sign_agree(self, v):
        nz = self.rho != 0
        return float(np.mean(np.sign(v[nz]) == np.sign(self.rho[nz]))) if nz.any() else np.nan
 
    @staticmethod
    def _flat(v):
        '''
        std over lags / RMS over lags, in [0, 1].
        0 = the same contribution on every lag (mean pooling); 1 = zero-mean pattern.
        '''
        rms = np.sqrt(np.mean(v ** 2))
        return float(v.std() / rms) if rms > 1e-12 else np.nan
 
    # ------------------------------------------------------------------ #
    # Per-run evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self):
        '''
        Compute all per-run metrics.
 
        Returns
        -------
        metrics : dict of scalars (one row of the results table)
          Fit (does the model reach the OLS benchmark?)
            mse_model, mse_ols, mse_gap      test MSE, and model minus OLS
            err_total                        ||total - rho||
            err_total_ols                    ||total - ols_coef||
            err_ols                          ||ols_coef - rho||
          Linearity (has the model collapsed to a linear map?)
            jac_spread                       mean ||J(X) - total|| / ||total||; 0 = linear
            lin_r2                           R^2 of y_hat on X; 1 = linear
          Attention route vs rho (does attention weight the wrong lags?)
            attn_share                       ||attention|| / ||total||
            attn_norm_ratio                  ||attention|| / ||rho||
            attn_cos_rho, attn_sign_agree    shape and sign agreement with rho
            attn_flat                        std/RMS over lags in [0,1]; ~0 = mean pooling
            value_norm_ratio, value_cos_rho  same for the value part
            score_share                      ||score|| / ||attention||; ~0 = weights barely move
            entropy_ratio                    mean attention row entropy / log T; 1 = uniform
          Compensation (does the head carry the AR map?) -- NaN for A0, which has
          no residual route, so its head is not a path from X to y_hat
            err_head                         ||head - ols_coef||; large = head is not the AR map
            comp_ratio                       err_head / err_total_ols
            head_cos_rho                     shape agreement of head with rho
        arrays : dict of lag-order vectors for saving / plotting and for
                 identification_test: rho, ols_coef, total, total_std, residual,
                 attention, value, score, head, w (h,), A_bar (h, T, T, time order)
        '''
        rho = self.rho
        ols_coef, mse_ols = self.ols()
        mse_model = float(np.mean((self.Y_test[:, 0, 0] - self.predict(self.X_test)) ** 2))
 
        J = self.jacobian()
        r = self.decompose(J)
        total, attention, value, score, head = (r['total'], r['attention'], r['value'],
                                                r['score'], r['head'])
        jac_spread = float(np.mean(np.linalg.norm(J - total, axis=1)) / np.linalg.norm(total))
        err_total_ols = float(np.linalg.norm(total - ols_coef))
        err_head = float(np.linalg.norm(head - ols_coef))
 
        metrics = {
            # fit
            'mse_model': mse_model, 'mse_ols': mse_ols, 'mse_gap': mse_model - mse_ols,
            'err_total': float(np.linalg.norm(total - rho)),
            'err_total_ols': err_total_ols,
            'err_ols': float(np.linalg.norm(ols_coef - rho)),
            # linearity
            'jac_spread': jac_spread,
            'lin_r2': self.linearity_r2(),
            # attention route vs rho
            'attn_share': self._ratio(attention, total),
            'attn_norm_ratio': self._ratio(attention, rho),
            'attn_cos_rho': self._cos(attention, rho),
            'attn_sign_agree': self._sign_agree(attention),
            'attn_flat': self._flat(attention),
            'value_norm_ratio': self._ratio(value, rho),
            'value_cos_rho': self._cos(value, rho),
            'score_share': self._ratio(score, attention),
            'entropy_ratio': r['entropy_ratio'],
            # compensation (residual models only)
            'err_head': err_head if self.has_residual else np.nan,
            'comp_ratio': (err_head / err_total_ols
                           if self.has_residual and err_total_ols > 0 else np.nan),
            'head_cos_rho': self._cos(head, rho) if self.has_residual else np.nan,
        }
        arrays = {
            'rho': rho, 'ols_coef': ols_coef,
            'total': total, 'total_std': J.std(axis=0),
            'residual': r['residual'], 'attention': attention,
            'value': value, 'score': score, 'head': head,
            'w': r['w'], 'A_bar': r['A_bar'],
        }
        return metrics, arrays
 
    # ------------------------------------------------------------------ #
    # Across-run tests
    # ------------------------------------------------------------------ #
    @staticmethod
    def consistency_test(results, group_cols=('ar_type', 'model', 'n_heads'),
                         n_col='n_samples', seed_col='data_seed', margin=0.1):
        '''
        Does the model's total coefficient error shrink with n like OLS does?
 
        Per data seed, fit log(err) = a + b log(n) for err_total and for err_ols.
        OLS gives b ~ -0.5. Under the collapse claim the model's slope matches it.
        Two tests on the paired slope difference d = b_model - b_ols across seeds:
          p_diff : two-sided t-test of d = 0 (rejecting = slopes differ)
          p_tost : TOST equivalence test, |d| < margin (small = slopes equivalent)
        Holm-adjusted versions of both are added across groups.
 
        Parameters
        ----------
        results : pd.DataFrame, one row per run, with group_cols, n_col, seed_col,
                  'err_total', 'err_ols'.
 
        Returns
        -------
        pd.DataFrame, one row per group.
        '''
        def slope(df, col):
            if df[n_col].nunique() < 2:
                return np.nan
            return np.polyfit(np.log(df[n_col].values), np.log(df[col].values), 1)[0]
 
        rows = []
        for keys, g in results.groupby(list(group_cols)):
            keys = keys if isinstance(keys, tuple) else (keys,)
            b_m, b_o = [], []
            for _, d in g.groupby(seed_col):
                bm, bo = slope(d, 'err_total'), slope(d, 'err_ols')
                if np.isfinite(bm) and np.isfinite(bo):
                    b_m.append(bm)
                    b_o.append(bo)
            b_m, b_o = np.array(b_m), np.array(b_o)
            d = b_m - b_o
            if len(d) >= 2 and d.std(ddof=1) > 0:
                p_diff = stats.ttest_1samp(d, 0.0).pvalue
                p_lo = stats.ttest_1samp(d, -margin, alternative='greater').pvalue
                p_hi = stats.ttest_1samp(d, margin, alternative='less').pvalue
                p_tost = max(p_lo, p_hi)
            else:
                p_diff, p_tost = np.nan, np.nan
            largest = g[g[n_col] == g[n_col].max()]
            rows.append({**dict(zip(group_cols, keys)),
                         'n_seeds': len(d),
                         'slope_model': b_m.mean() if len(d) else np.nan,
                         'slope_ols': b_o.mean() if len(d) else np.nan,
                         'slope_diff': d.mean() if len(d) else np.nan,
                         'p_diff': p_diff, 'p_tost': p_tost,
                         'err_total_at_max_n': largest['err_total'].mean(),
                         'err_ols_at_max_n': largest['err_ols'].mean()})
        out = pd.DataFrame(rows)
        out['p_diff_holm'] = Evaluator_H0._holm(out['p_diff'].values)
        out['p_tost_holm'] = Evaluator_H0._holm(out['p_tost'].values)
        return out

    @staticmethod
    def identification_test(runs, group_cols=('data_seed', 'ar_type', 'n_samples',
                                              'model', 'n_heads'),
                            init_col='init_seed'):
        '''
        Is the split between the residual and attention routes arbitrary?
 
        Runs in one group share the same data and differ only in the initialization
        seed, so the total should be (nearly) the same across them. If the routes
        vary a lot while the total does not, the split is not identified and the
        attention's contribution is whatever the head happened to offset.
 
        R_attn = mean over lags of std_s(attention_k) / mean over lags of std_s(total_k)
        R_head = same with the head weights
        R >> 1 means non-identified split. Also reports the mean pairwise cosine of
        the attention route across seeds (near 1 = reproducible direction).
        For A0 there is no residual route (attention = total), so R_attn is NaN;
        R_head still shows whether the head weights are pinned down.
 
        Parameters
        ----------
        runs : list of (meta, arrays) pairs, where meta is the dict of run settings
               (must contain group_cols and init_col) and arrays is the second output
               of evaluate().
 
        Returns
        -------
        pd.DataFrame, one row per group with at least two init seeds.
        '''
        groups = {}
        for meta, arr in runs:
            key = tuple(meta[c] for c in group_cols)
            groups.setdefault(key, []).append(arr)
 
        rows = []
        for key, arrs in groups.items():
            if len(arrs) < 2:
                continue
            tot = np.stack([a['total'] for a in arrs])
            att = np.stack([a['attention'] for a in arrs])
            head = np.stack([a['head'] for a in arrs])
            sd_tot = tot.std(0, ddof=1).mean()
            sd_att = att.std(0, ddof=1).mean()
            sd_head = head.std(0, ddof=1).mean()
            cos = [Evaluator_H0._cos(att[i], att[j])
                   for i in range(len(att)) for j in range(i + 1, len(att))]
            is_a0 = 'model' in group_cols and key[list(group_cols).index('model')] == 'A0'
            rows.append({**dict(zip(group_cols, key)),
                         'n_init': len(arrs),
                         'sd_total': sd_tot, 'sd_attention': sd_att, 'sd_head': sd_head,
                         'R_attn': sd_att / sd_tot if sd_tot > 0 and not is_a0 else np.nan,
                         'R_head': sd_head / sd_tot if sd_tot > 0 else np.nan,
                         'attn_cos_across_seeds': float(np.nanmean(cos))})
        return pd.DataFrame(rows)
 
    @staticmethod
    def heads_test(results, group_cols=('ar_type', 'n_samples'), head_col='n_heads',
                   metrics=('mse_model', 'err_total', 'jac_spread', 'attn_norm_ratio')):
        '''
        Do more heads change anything? One-way ANOVA across h within each group,
        using seeds as replicates. Under the collapse claim, no metric depends on h.
 
        Returns
        -------
        pd.DataFrame, one row per (group, metric): mean per h and the ANOVA p-value.
        '''
        rows = []
        for keys, g in results.groupby(list(group_cols)):
            keys = keys if isinstance(keys, tuple) else (keys,)
            hs = sorted(g[head_col].unique())
            if len(hs) < 2:
                continue
            for m in metrics:
                samples = [g.loc[g[head_col] == h, m].dropna().values for h in hs]
                ok = all(len(s) >= 2 for s in samples)
                p = stats.f_oneway(*samples).pvalue if ok else np.nan
                rows.append({**dict(zip(group_cols, keys)), 'metric': m,
                             **{f'mean_h{h}': s.mean() if len(s) else np.nan
                                for h, s in zip(hs, samples)},
                             'p_anova': p})
        return pd.DataFrame(rows)
 
    @staticmethod
    def _holm(p):
        '''Holm-Bonferroni adjusted p-values (NaNs left as NaN).'''
        p = np.asarray(p, dtype=float)
        adj = np.full_like(p, np.nan)
        idx = np.where(~np.isnan(p))[0]
        m = len(idx)
        if m == 0:
            return adj
        order = idx[np.argsort(p[idx])]
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adj[i] = min(1.0, running)
        return adj

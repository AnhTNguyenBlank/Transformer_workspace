from src.models import *
import numpy as np
from scipy.signal import lfilter
from numpy.lib.stride_tricks import sliding_window_view

import pandas as pd
import tensorflow as tf
from scipy import stats
from scipy.spatial.distance import jensenshannon


def show(step, name, t):
    print(f"{step:<6}{name:<34}{str(tuple(t.shape)):>16}")

def trace(enc, x):
    print(f"{'step':<6}{'operation':<34}{'shape':>16}")
    print("-" * 56)
    show("1", "input X = H0", x)
    h = x
    for i, layer in enumerate(enc.layers_):
        mha = layer.multihead_attention

        # Keras keeps a heads axis: Q, K, V are (B, T, h, d_k)
        show("2", f"[block {i}] Q = X W_Q", mha._query_dense(h))
        show("2", "K = X W_K", mha._key_dense(h))
        show("2", "V = X W_V", mha._value_dense(h))

        attn, scores = mha(query=h, value=h, key=h, return_attention_scores=True)
        show("3-4", "softmax(QK^T/sqrt(d_k))", scores)      # (B, h, T, T)
        show("5", "Attn(X) = O W_O", attn)

        z = layer.add_norm1(h, attn)
        show("6", "Z = X + Attn(X)", z)
        hidden = layer.feed_forward.activation(layer.feed_forward.fully_connected1(z))
        show("7", "FFN hidden = ReLU(Z W1 + b1)", hidden)
        f = layer.feed_forward(z)
        show("7", "F = hidden W2 + b2", f)
        h = layer.add_norm2(z, f)
        show("8", "H1 = Z + F", h)

    flat = enc.flatten(h)
    show("9", "vec(H1)", flat)
    y = enc.head(flat)
    show("9", "y = vec(H1) W_H + b_H", y)
    out = enc.reshape(y)
    show("10", "Y_hat = reshape(y)", out)
    return out

class Data_Generator():
    '''
    Generate a stationary univariate AR(p) series and split it into
    sliding-window (X, Y) samples for direct S-step-ahead forecasting.

    Model: x_t = sum_{k=1..p} rho_k * x_{t-k} + eps_t,  eps_t ~ N(0, sigma^2)

    Parameters
    ----------
    initial_rho : array-like or None, user-specified AR coefficients (rho_1..rho_p),
                  used only when dataset_type == 'custom'.
    T           : int, lookback length (number of input time steps per sample).
    S           : int, look-ahead length (number of target time steps per sample).
    n           : int, length of the series kept after burn-in (data size).
    burn_in     : int, initial steps discarded so the series reaches its stationary
                  distribution; use a larger value for persistent processes.
    sigma       : float, standard deviation of the Gaussian innovations eps_t.
    train_size  : float in (0, 1), fraction of the series used for training.
    seed        : int, default 0, seed for all random draws (innovations and R5 coefficients).
    p           : int or None, default None, AR order; None means p = T.
    scale       : float, default 0.95, target sum of |rho_k| for R1 and R5 (must be < 1).

    Attributes (set by generate)
    ----------------------------
    rho : np.ndarray (p,), true AR coefficients; rho[0] is lag 1.
    '''
    def __init__(self, initial_rho, T, S, n, burn_in, sigma, train_size,
                 seed=0, p=None, scale=0.95):
        self.initial_rho = initial_rho
        self.T = T
        self.S = S
        self.n = n
        self.burn_in = burn_in
        self.sigma = sigma
        self.train_size = train_size
        self.seed = seed
        self.p = T if p is None else p
        self.scale = scale
        self.rho = None

    def _get_rho(self, dataset_type, rng):
        p = self.p
        if dataset_type == 'R1':
            rho = np.full(p, self.scale / p)
        elif dataset_type == 'R2':
            rho = 0.45 * 0.5 ** np.arange(p)
        elif dataset_type == 'R3':
            rho = 0.45 * (-0.5) ** np.arange(p)
        elif dataset_type == 'R4':
            rho = np.zeros(p)
            rho[0] = 0.9
        elif dataset_type == 'R5':
            rho = rng.normal(0, 1, size=p)
            rho = self.scale * rho / np.sum(np.abs(rho))
        elif dataset_type == 'custom':
            rho = np.asarray(self.initial_rho, dtype=float)
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")

        # stationarity check: all roots of z^p - rho_1 z^{p-1} - ... - rho_p inside the unit circle
        assert np.all(np.abs(np.roots(np.r_[1.0, -rho])) < 1), "AR process is not stationary"
        return rho

    def _simulate_ar(self, rho, n_series, rng):
        eps = rng.normal(0, self.sigma, size=(self.n + self.burn_in, n_series))
        return lfilter([1.0], np.r_[1.0, -rho], eps, axis=0)[self.burn_in:]  # (n, n_series)

    def generate(self, dataset_type):
        '''
        Parameters
        ----------
        dataset_type : str, one of 'R1' (uniform), 'R2' (geometric decay),
                       'R3' (alternating geometric), 'R4' (single lag),
                       'R5' (random), 'custom' (uses initial_rho).

        Returns
        -------
        X_train : (n_train_samples, T, 1) float32
        Y_train : (n_train_samples, S, 1) float32
        X_test  : (n_test_samples, T, 1) float32
        Y_test  : (n_test_samples, S, 1) float32
        '''
        rng = np.random.default_rng(self.seed)
        rho = self._get_rho(dataset_type, rng)
        self.rho = rho

        x = self._simulate_ar(rho, 1, rng)[:, 0]

        n_train = int(self.train_size * len(x))
        embargo = self.T + self.S + 1

        w = sliding_window_view(x, self.T + self.S)          # (samples, T+S)
        X = w[:, :self.T, None].astype("float32")             # (samples, T, 1)
        Y = w[:, self.T:, None].astype("float32")             # (samples, S, 1)

        split = n_train - self.T - self.S + 1
        X_train, Y_train = X[:split], Y[:split]
        X_test,  Y_test  = X[embargo + split:], Y[embargo + split:]

        return X_train, Y_train, X_test, Y_test

class Evaluator_H0():
    '''
    Evaluate one trained TSEncoder against the true AR coefficients (H0: attention
    learns the wrong magnitude / puts weight on the wrong lags).

    Per run (one seed, one data size, one AR type, one model), it computes:
      - beta : implied AR coefficients d y_hat / d x_{T+1-k}, per test sample (Jacobian)
      - OLS  : closed-form linear AR(T) fit, the consistent reference
      - attn : last-row attention scores (token x_T attending over the window)
    and summarises them into metrics (see evaluate()).

    Across runs, consistency_test() runs the primary test: does the model's
    coefficient error shrink with data size like OLS does, or level off?

    Conventions
    -----------
    Every coefficient-like vector is returned in LAG ORDER: index 0 = lag 1 (x_T),
    index T-1 = lag T (x_1), matching rho[0] = lag 1.
    Univariate only (N = 1); the forecast used is the first horizon step (S index 0).

    Parameters
    ----------
    model      : trained TSEncoder.
    rho        : np.ndarray (p,), true AR coefficients (Data_Generator.rho). If p < T,
                 it is zero-padded to length T for comparison.
    X_train    : (n_train, T, 1) float32, used for OLS and the ACF.
    Y_train    : (n_train, S, 1) float32.
    X_test     : (n_test, T, 1) float32, used for beta, attention scores and MSE.
    Y_test     : (n_test, S, 1) float32.
    batch_size : int, default 4096, batch size for Jacobian / attention computation.
    max_eval   : int or None, default 20000, cap on test samples used for beta and
                 attention (they are per-sample, so a subsample is enough); None = all.
    layer_idx  : int, default 0, which encoder layer's attention to read. Only layer 0
                 is supported, because its input is X itself.
    '''
    def __init__(self, model, rho, X_train, Y_train, X_test, Y_test,
                 batch_size=4096, max_eval=20000, layer_idx=0):
        if layer_idx != 0:
            raise NotImplementedError("Only layer 0 attention is supported (its input is X).")
        self.model = model
        self.X_train, self.Y_train = X_train, Y_train
        self.X_test, self.Y_test = X_test, Y_test
        self.T = X_train.shape[1]
        self.batch_size = batch_size
        self.layer_idx = layer_idx

        rho = np.asarray(rho, dtype=float).ravel()
        self.rho = np.pad(rho, (0, max(0, self.T - len(rho))))[:self.T]

        n_eval = len(X_test) if max_eval is None else min(max_eval, len(X_test))
        self.X_eval = X_test[:n_eval]

    # ------------------------------------------------------------------ #
    # Raw quantities
    # ------------------------------------------------------------------ #
    def ols(self):
        '''
        OLS of y_{T+1} on (x_1..x_T) with intercept.

        Returns
        -------
        coef : (T,) in lag order.
        mse  : float, test MSE of the OLS predictor.
        '''
        Xtr = self.X_train[:, :, 0].astype(np.float64)
        ytr = self.Y_train[:, 0, 0].astype(np.float64)
        A = np.c_[np.ones(len(Xtr)), Xtr]
        w, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        coef = w[1:][::-1]

        Xte = self.X_test[:, :, 0].astype(np.float64)
        y_pred = w[0] + Xte @ w[1:]
        mse = float(np.mean((self.Y_test[:, 0, 0] - y_pred) ** 2))
        return coef, mse

    def jacobian(self):
        '''
        Per-sample implied AR coefficients beta_k = d y_hat / d x_{T+1-k}.
        Samples are independent (no batch statistics, dropout off), so the gradient
        of the summed output equals the per-sample gradient.

        Returns
        -------
        beta : (n_eval, T) in lag order.
        '''
        out = []
        for i in range(0, len(self.X_eval), self.batch_size):
            X = tf.convert_to_tensor(self.X_eval[i:i + self.batch_size])
            with tf.GradientTape() as tape:
                tape.watch(X)
                y = self.model(X, training=False)[:, 0, 0]
            out.append(tape.gradient(y, X).numpy()[:, ::-1, 0])
        return np.concatenate(out, axis=0)

    def attention_last_row(self):
        '''
        Softmax attention scores of the last query token (x_T) over the window.

        Returns
        -------
        scores : (n_eval, h, T) in lag order; each row sums to 1 over T.
        '''
        mha = self.model.layers_[self.layer_idx].multihead_attention
        out = []
        for i in range(0, len(self.X_eval), self.batch_size):
            X = tf.convert_to_tensor(self.X_eval[i:i + self.batch_size])
            _, s = mha(query=X, value=X, key=X,
                       return_attention_scores=True, training=False)   # (b, h, T, T)
            out.append(s.numpy()[:, :, -1, ::-1])
        return np.concatenate(out, axis=0)

    def acf_target(self):
        '''
        Correlation between the target y_{T+1} and each input lag, from training data:
        acf[k-1] = corr(y_{T+1}, x_{T+1-k}), k = 1..T (lag order, comparable to rho).

        Returns
        -------
        acf : (T,)
        '''
        y = self.Y_train[:, 0, 0]
        X = self.X_train[:, ::-1, 0]
        return np.array([np.corrcoef(y, X[:, k])[0, 1] for k in range(self.T)])

    def model_mse(self):
        '''Test MSE of the trained model on the first horizon step.'''
        y_pred = self.model.predict(self.X_test, batch_size=self.batch_size, verbose=0)
        return float(np.mean((self.Y_test[:, 0, 0] - y_pred[:, 0, 0]) ** 2))

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _simplex(v):
        '''|v| / sum|v|, i.e. the weight allocation over lags.'''
        a = np.abs(np.asarray(v, dtype=float))
        s = a.sum()
        return a / s if s > 0 else np.full_like(a, 1.0 / len(a))

    @staticmethod
    def _cosine(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan

    @staticmethod
    def _spearman(a, b):
        '''Spearman rank correlation; NaN when either vector is constant (e.g. R1).'''
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return np.nan
        return float(stats.spearmanr(a, b).statistic)

    # ------------------------------------------------------------------ #
    # Per-run evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self):
        '''
        Compute all per-run metrics.

        Returns
        -------
        metrics : dict of scalars, ready to append to a results table:
            mse_model, mse_ols         : test MSE (first horizon step)
            err_model, err_ols         : ||mean(beta) - rho||_2 and ||ols_coef - rho||_2  [primary]
            sum_beta, sum_rho          : scale of implied vs true coefficients            [secondary]
            cos_beta_rho               : shape agreement of mean(beta) with rho           [secondary]
            sign_agree                 : fraction of lags with sign(mean beta) == sign(rho),
                                         over lags with rho != 0 (meaningful for R3, R5)  [secondary]
            beta_spread                : mean over lags of std(beta) across samples;
                                         0 for any linear model                           [secondary]
            js_attn_rho, js_attn_acf   : Jensen-Shannon distance of mean attention (heads
                                         averaged) to |rho|/sum|rho| and to |acf|/sum|acf| [attribution]
            spearman_attn_rho          : rank agreement of mean attention with |rho|      [attribution]
        arrays : dict of arrays for saving / plotting (all lag order):
            rho, ols_coef, beta_mean, beta_std, beta_pct (fraction of per-sample beta_k
            below rho_k, i.e. where rho falls in the beta distribution), acf,
            attn_mean (h, T), attn_mean_all (T,)
        '''
        rho = self.rho
        ols_coef, mse_ols = self.ols()
        beta = self.jacobian()
        attn = self.attention_last_row()
        acf = self.acf_target()

        beta_mean = beta.mean(axis=0)
        beta_std = beta.std(axis=0)
        beta_pct = (beta < rho[None, :]).mean(axis=0)

        attn_mean = attn.mean(axis=0)              # (h, T)
        attn_mean_all = attn_mean.mean(axis=0)     # (T,)

        nz = rho != 0
        sign_agree = float(np.mean(np.sign(beta_mean[nz]) == np.sign(rho[nz]))) if nz.any() else np.nan

        metrics = {
            'mse_model': self.model_mse(),
            'mse_ols': mse_ols,
            'err_model': float(np.linalg.norm(beta_mean - rho)),
            'err_ols': float(np.linalg.norm(ols_coef - rho)),
            'sum_beta': float(beta_mean.sum()),
            'sum_rho': float(rho.sum()),
            'cos_beta_rho': self._cosine(beta_mean, rho),
            'sign_agree': sign_agree,
            'beta_spread': float(beta_std.mean()),
            'js_attn_rho': float(jensenshannon(attn_mean_all, self._simplex(rho), base=2)),
            'js_attn_acf': float(jensenshannon(attn_mean_all, self._simplex(acf), base=2)),
            'spearman_attn_rho': self._spearman(attn_mean_all, np.abs(rho)),
        }
        arrays = {
            'rho': rho, 'ols_coef': ols_coef,
            'beta_mean': beta_mean, 'beta_std': beta_std, 'beta_pct': beta_pct,
            'acf': acf, 'attn_mean': attn_mean, 'attn_mean_all': attn_mean_all,
        }
        return metrics, arrays

    # ------------------------------------------------------------------ #
    # Across-run primary test
    # ------------------------------------------------------------------ #
    @staticmethod
    def consistency_test(results, group_cols=('ar_type', 'model'),
                         n_col='n_samples', seed_col='seed'):
        '''
        Primary test: does coefficient error shrink with data size like OLS?

        For each seed, fit log(err) = a + b * log(n) separately for the model and for OLS.
        OLS should give b close to -0.5 (consistent estimator). A model slope near 0
        means the error levels off as n grows, i.e. a structural (not finite-sample)
        error, supporting H0. The slopes are compared across seeds with a paired
        one-sided t-test (H1: model slope > OLS slope).

        Parameters
        ----------
        results    : pd.DataFrame, one row per run, with columns group_cols, n_col,
                     seed_col, 'err_model', 'err_ols' (the metrics from evaluate()).
        group_cols : columns defining one test (default: per AR type and model).
        n_col      : column holding the data size.
        seed_col   : column holding the seed.

        Returns
        -------
        pd.DataFrame, one row per group: mean slopes, the paired t statistic, p-value
        and Holm-adjusted p-value across groups, and the mean errors at the largest n.
        '''
        def slope(df, col):
            x, y = np.log(df[n_col].values), np.log(df[col].values)
            return np.polyfit(x, y, 1)[0] if df[n_col].nunique() > 1 else np.nan

        rows = []
        for keys, g in results.groupby(list(group_cols)):
            per_seed = g.groupby(seed_col).apply(
                lambda d: pd.Series({'b_model': slope(d, 'err_model'),
                                     'b_ols': slope(d, 'err_ols')}),
                include_groups=False).dropna()
            if len(per_seed) >= 2:
                t, p = stats.ttest_rel(per_seed['b_model'], per_seed['b_ols'],
                                       alternative='greater')
            else:
                t, p = np.nan, np.nan
            largest = g[g[n_col] == g[n_col].max()]
            rows.append({**dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,))),
                         'n_seeds': len(per_seed),
                         'slope_model': per_seed['b_model'].mean(),
                         'slope_ols': per_seed['b_ols'].mean(),
                         't_stat': t, 'p_value': p,
                         'err_model_at_max_n': largest['err_model'].mean(),
                         'err_ols_at_max_n': largest['err_ols'].mean()})

        out = pd.DataFrame(rows)
        out['p_holm'] = Evaluator_H0._holm(out['p_value'].values)
        return out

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

class Data_Generator_chronos(Data_Generator):
    '''
    Multivariate extension of Data_Generator for Chronos-2 experiments:
      - case='independent': N mutually independent stationary AR(p) variates.
      - case='duplicates' : B distinct AR(p) bundle series, with bundle b
                            replicated len_CB[b] times (N = sum(len_CB)).
      - case='dependent'  : shared AR(p) latent factor z_t with N noisy variates
                            X_{t,j} = lambda_j * z_t + sqrt(1 - lambda_j^2) * eta_{j,t},
                            where eta_{j,t} is i.i.d. white noise matched to Var(z_t).

    Additional Parameters
    ---------------------
    case        : str, 'independent', 'duplicates', or 'dependent'.
    N           : int or None, number of variates (used for 'independent' and 'dependent').
    B           : int or None, number of bundles (used for 'duplicates').
    len_CB      : int, list/array of int, or None, bundle sizes (used for 'duplicates').
    lam         : float in [0, 1], default 0.75, factor loading magnitude |lambda_j|
                  for case='dependent'.
    lambda_mode : str, default 'same', loading sign pattern for case='dependent':
                  - 'same'       : all +lam
                  - 'balanced'   : half +lam, half -lam
                  - 'imbalanced' : (1 - neg_frac) +lam, neg_frac -lam
    neg_frac    : float in (0, 1), default 0.2, fraction of negative loadings when
                  lambda_mode='imbalanced'.

    Attributes (set by generate)
    ----------------------------
    M      : np.ndarray (N, B) float32, cluster/sign membership matrix.
    N_eff  : int, total number of variates N in the generated dataset.
    '''
    def __init__(self, initial_rho, T, S, n, burn_in, sigma, train_size,
                 case='independent', N=None, B=None, len_CB=None,
                 lam=0.75, lambda_mode='same', neg_frac=0.2,
                 seed=0, p=None, scale=0.95):
        super().__init__(initial_rho, T, S, n, burn_in, sigma, train_size,
                         seed=seed, p=p, scale=scale)
        self.case = case
        self.N = N
        self.B = B
        self.len_CB = len_CB
        self.lam = lam
        self.lambda_mode = lambda_mode
        self.neg_frac = neg_frac
        self.M = None
        self.N_eff = None

    def _get_lambdas(self):
        assert self.N is not None and self.N >= 1, "Provide N >= 1 for dependent case."
        assert 0.0 <= self.lam <= 1.0, "lam must be in [0, 1]."

        if self.lambda_mode == 'same':
            return np.full(self.N, self.lam, dtype=np.float64)
        elif self.lambda_mode == 'balanced':
            n_pos = self.N // 2
            return np.r_[np.full(n_pos, self.lam), np.full(self.N - n_pos, -self.lam)]
        elif self.lambda_mode == 'imbalanced':
            assert 0.0 < self.neg_frac < 1.0, "neg_frac must be in (0, 1)."
            n_neg = max(1, int(round(self.neg_frac * self.N))) if self.N > 1 else 0
            n_pos = self.N - n_neg
            return np.r_[np.full(n_pos, self.lam), np.full(n_neg, -self.lam)]
        else:
            raise ValueError(f"Unknown lambda_mode: {self.lambda_mode}")

    def _stationary_std(self, rho):
        # Exact stationary std of AR(p) via MA(infinity) impulse response weights
        imp = np.zeros(max(self.burn_in, 500), dtype=np.float64)
        imp[0] = 1.0
        psi = lfilter([1.0], np.r_[1.0, -rho], imp)
        return self.sigma * np.sqrt(np.sum(psi ** 2))

    def generate(self, dataset_type):
        '''
        Returns
        -------
        X_train : (n_train_samples, T, N) float32
        Y_train : (n_train_samples, S, N) float32
        X_test  : (n_test_samples, T, N) float32
        Y_test  : (n_test_samples, S, N) float32
        '''
        rng = np.random.default_rng(self.seed)
        rho = self._get_rho(dataset_type, rng)
        self.rho = rho

        if self.case == 'independent':
            assert self.N is not None and self.N >= 1, "Provide N >= 1 for independent case."
            series = self._simulate_ar(rho, self.N, rng)                     # (n, N)
            self.N_eff = self.N
            self.M = np.eye(self.N, dtype=np.float32)

        elif self.case == 'duplicates':
            assert self.B is not None and self.B >= 1, "Provide B >= 1 for duplicates case."
            assert self.len_CB is not None, "Provide len_CB for duplicates case."
            if np.isscalar(self.len_CB):
                counts = [int(self.len_CB)] * self.B
            else:
                counts = [int(c) for c in self.len_CB]
                assert len(counts) == self.B, "len(len_CB) must equal B."

            base = self._simulate_ar(rho, self.B, rng)                       # (n, B)
            series = np.repeat(base, counts, axis=1)                         # (n, N)
            self.N_eff = sum(counts)

            M = np.zeros((self.N_eff, self.B), dtype=np.float32)
            idx = 0
            for b, c in enumerate(counts):
                M[idx:idx + c, b] = 1.0
                idx += c
            self.M = M

        elif self.case == 'dependent':
            lambdas = self._get_lambdas()                                    # (N,)
            z = self._simulate_ar(rho, 1, rng)                               # (n, 1)
            sigma_z = self._stationary_std(rho)
            eta = rng.normal(0.0, sigma_z, size=(self.n, self.N))            # (n, N)
            series = z * lambdas[None, :] + np.sqrt(1.0 - lambdas[None, :] ** 2) * eta
            self.N_eff = self.N

            # Sign-group membership matrix M: (N, 1) for same-sign, (N, 2) for mixed-sign
            pos = (lambdas >= 0).astype(np.float32)
            neg = (lambdas < 0).astype(np.float32)
            self.M = pos[:, None] if neg.sum() == 0 else np.column_stack([pos, neg])

        else:
            raise ValueError(f"Unknown case: {self.case}")

        n_train = int(self.train_size * len(series))
        embargo = self.T + self.S + 1

        # sliding_window_view on axis 0 -> (samples, N, T+S) -> transpose to (samples, T+S, N)
        w = sliding_window_view(series, self.T + self.S, axis=0).transpose(0, 2, 1)
        X = w[:, :self.T, :].astype("float32")                               # (samples, T, N)
        Y = w[:, self.T:, :].astype("float32")                               # (samples, S, N)

        split = n_train - self.T - self.S + 1
        X_train, Y_train = X[:split], Y[:split]
        X_test,  Y_test  = X[embargo + split:], Y[embargo + split:]

        return X_train, Y_train, X_test, Y_test

class Data_Generator_chronos_VAR(Data_Generator):
    '''
    Multivariate VAR(p) extension of Data_Generator for Chronos-2 experiments,
    preserving Q3's same / balanced / imbalanced sign structure and R2 AR(p) dynamics:

      x_t = sum_{l=1..p} A_l x_{t-l} + eps_t
      A_l = rho_l * ((1 - lam^2) * I_N + (lam^2 / N) * s s^T)
      eps_t = u_t * lambdas + sqrt(1 - lambdas^2) * e_t

    where s_j in {+1, -1} is determined by lambda_mode and lambdas = lam * s.
    '''
    def __init__(self, initial_rho, T, S, n, burn_in, sigma, train_size,
                 N, lam=0.75, lambda_mode='same', neg_frac=0.2,
                 seed=0, p=5, scale=0.95, initial_A=None):
        super().__init__(initial_rho, T, S, n, burn_in, sigma, train_size,
                         seed=seed, p=p, scale=scale)
        self.N = N
        self.lam = lam
        self.lambda_mode = lambda_mode
        self.neg_frac = neg_frac
        self.initial_A = initial_A

        self.A = None
        self.lambdas = None
        self.Sigma_eps = None
        self.M = None
        self.N_eff = N

    def _get_signs(self):
        assert self.N is not None and self.N >= 1, "Provide N >= 1."
        assert 0.0 <= self.lam <= 1.0, "lam must be in [0, 1]."

        if self.lambda_mode == 'same':
            return np.ones(self.N, dtype=np.float64)
        elif self.lambda_mode == 'balanced':
            n_pos = self.N // 2
            return np.r_[np.ones(n_pos), -np.ones(self.N - n_pos)]
        elif self.lambda_mode == 'imbalanced':
            assert 0.0 < self.neg_frac < 1.0, "neg_frac must be in (0, 1)."
            n_neg = max(1, int(round(self.neg_frac * self.N))) if self.N > 1 else 0
            n_pos = self.N - n_neg
            return np.r_[np.ones(n_pos), -np.ones(n_neg)]
        else:
            raise ValueError(f"Unknown lambda_mode: {self.lambda_mode}")

    @staticmethod
    def _companion_spectral_radius(A):
        p, N, _ = A.shape
        C = np.zeros((p * N, p * N), dtype=np.float64)
        C[:N, :] = np.hstack([A[l] for l in range(p)])
        if p > 1:
            C[N:, :-N] = np.eye((p - 1) * N, dtype=np.float64)
        return float(np.max(np.abs(np.linalg.eigvals(C))))

    def _get_A(self, rho, signs):
        if self.initial_A is not None:
            A = np.asarray(self.initial_A, dtype=np.float64)
            assert A.shape == (self.p, self.N, self.N), "initial_A must have shape (p, N, N)."
        else:
            base_mat = (
                (1.0 - self.lam ** 2) * np.eye(self.N, dtype=np.float64)
                + (self.lam ** 2 / self.N) * np.outer(signs, signs)
            )
            A = rho[:, None, None] * base_mat[None, :, :]

        assert self._companion_spectral_radius(A) < 1.0, "VAR process is not stationary."
        return A

    def _simulate_var(self, A, lambdas, rng):
        total = self.n + self.burn_in
        u = rng.normal(0.0, self.sigma, size=(total, 1))
        e = rng.normal(0.0, self.sigma, size=(total, self.N))
        eps = u * lambdas[None, :] + np.sqrt(1.0 - lambdas[None, :] ** 2) * e

        x = np.zeros((total, self.N), dtype=np.float64)
        for t in range(self.p, total):
            acc = eps[t].copy()
            for l in range(self.p):
                acc += A[l] @ x[t - 1 - l]
            x[t] = acc

        return x[self.burn_in:]                                             # (n, N)

    def generate(self, dataset_type='R2'):
        '''
        Parameters
        ----------
        dataset_type : str, e.g. 'R2' (passed to Data_Generator._get_rho).

        Returns
        -------
        X_train : (n_train_samples, T, N) float32
        Y_train : (n_train_samples, S, N) float32
        X_test  : (n_test_samples, T, N) float32
        Y_test  : (n_test_samples, S, N) float32
        '''
        rng = np.random.default_rng(self.seed)
        rho = self._get_rho(dataset_type, rng)
        self.rho = rho

        signs = self._get_signs()
        lambdas = self.lam * signs
        A = self._get_A(rho, signs)

        self.A = A
        self.lambdas = lambdas
        self.Sigma_eps = (self.sigma ** 2) * (
            np.outer(lambdas, lambdas) + np.diag(1.0 - lambdas ** 2)
        )
        self.N_eff = self.N

        pos = (signs > 0).astype(np.float32)
        neg = (signs < 0).astype(np.float32)
        self.M = pos[:, None] if neg.sum() == 0 else np.column_stack([pos, neg])

        series = self._simulate_var(A, lambdas, rng)                        # (n, N)

        n_train = int(self.train_size * len(series))
        embargo = self.T + self.S + 1

        w = sliding_window_view(series, self.T + self.S, axis=0).transpose(0, 2, 1)
        X = w[:, :self.T, :].astype("float32")                              # (samples, T, N)
        Y = w[:, self.T:, :].astype("float32")                              # (samples, S, N)

        split = n_train - self.T - self.S + 1
        X_train, Y_train = X[:split], Y[:split]
        X_test,  Y_test  = X[embargo + split:], Y[embargo + split:]

        return X_train, Y_train, X_test, Y_test

class Data_Generator_chronos_nonlinear:
    """
    Stationary nonlinear VAR(1) generator with rank-1 tanh cross-channel coupling:
        X_t = alpha * X_{t-1} + (beta / N) * (s @ s.T) @ tanh(kappa * X_{t-1}) + eps_t
    where s in {+1, -1}^N is determined by `lambda_mode` ('same', 'balanced', 'imbalanced').
    Strict stationarity is guaranteed whenever |alpha| < 1 (for any N, beta, kappa).
    """

    def __init__(
        self,
        T: int = 10,
        S: int = 1,
        n: int = 1250,
        burn_in: int = 2000,
        sigma: float = 1.0,
        train_size: float = 0.8,
        N: int = 50,
        alpha: float = 0.3,
        beta: float = 0.5,
        kappa: float = 1.0,
        lambda_mode: str = "same",
        neg_frac: float = 0.2,
        lam: float = 0.0,
        corr_eps: bool = False,
        seed: int = 12345,
    ):
        if abs(alpha) >= 1.0:
            raise ValueError(f"|alpha| must be < 1 for stationarity, got alpha={alpha}")
        if lambda_mode not in ("same", "balanced", "imbalanced"):
            raise ValueError(f"Unknown lambda_mode: {lambda_mode}")
        if corr_eps and not (0.0 <= abs(lam) < 1.0):
            raise ValueError(f"|lam| must be in [0, 1) when corr_eps=True, got lam={lam}")

        self.T = T
        self.S = S
        self.n = n
        self.burn_in = burn_in
        self.sigma = sigma
        self.train_size = train_size
        self.N = N
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.lambda_mode = lambda_mode
        self.neg_frac = neg_frac
        self.lam = lam
        self.corr_eps = corr_eps
        self.seed = seed

        self.s = self._build_signs()
        self.Sigma_eps = self._build_sigma_eps()

    def _build_signs(self) -> np.ndarray:
        s = np.ones(self.N, dtype=np.float64)
        if self.lambda_mode == "same":
            return s
        elif self.lambda_mode == "balanced":
            n_neg = self.N // 2
        else:  # 'imbalanced'
            n_neg = int(round(self.N * self.neg_frac))
        if n_neg > 0:
            s[-n_neg:] = -1.0
        return s

    def _build_sigma_eps(self) -> np.ndarray:
        if not self.corr_eps or self.lam == 0.0:
            return (self.sigma ** 2) * np.eye(self.N, dtype=np.float64)
        # Factor-correlated innovations with identical diagonal = sigma^2
        return (self.sigma ** 2) * (
            (1.0 - self.lam ** 2) * np.eye(self.N, dtype=np.float64)
            + (self.lam ** 2) * np.outer(self.s, self.s)
        )

    def _sample_innovations(self, rng: np.random.Generator, total_steps: int) -> np.ndarray:
        if not self.corr_eps or self.lam == 0.0:
            return rng.normal(0.0, self.sigma, size=(total_steps, self.N))
        # O(total_steps * N) factor draw matching Sigma_eps exactly
        z = rng.normal(0.0, self.sigma, size=(total_steps, 1))
        eta = rng.normal(0.0, self.sigma, size=(total_steps, self.N))
        return self.lam * (z * self.s[None, :]) + np.sqrt(1.0 - self.lam ** 2) * eta

    def simulate(self) -> np.ndarray:
        """Simulate the full (n, N) series after burn-in."""
        rng = np.random.default_rng(self.seed)
        total_steps = self.burn_in + self.n
        eps = self._sample_innovations(rng, total_steps)

        X = np.zeros((total_steps, self.N), dtype=np.float64)
        s = self.s
        inv_N = 1.0 / self.N

        for t in range(1, total_steps):
            x_prev = X[t - 1]
            # f_{t-1} = (1/N) * sum_l s_l * tanh(kappa * x_{t-1, l})
            f_prev = inv_N * np.dot(s, np.tanh(self.kappa * x_prev))
            X[t] = self.alpha * x_prev + self.beta * f_prev * s + eps[t]

        return X[self.burn_in:]

    def generate(self, ar_type=None):
        """
        Return (X_tr, Y_tr, X_te, Y_te) with shapes:
            X_*: (M_*, T, N),  Y_*: (M_*, S, N)
        `ar_type` is accepted for drop-in compatibility with Data_Generator_chronos_VAR.
        """
        series = self.simulate()
        M_tot = self.n - self.T - self.S + 1
        embargo = self.T + self.S + 1
        M_tr = int(M_tot * self.train_size)
        te_start = M_tr + embargo

        if te_start >= M_tot:
            raise ValueError(
                f"Not enough samples after embargo: M_tot={M_tot}, M_tr={M_tr}, embargo={embargo}"
            )

        X_all = np.empty((M_tot, self.T, self.N), dtype=np.float64)
        Y_all = np.empty((M_tot, self.S, self.N), dtype=np.float64)
        for i in range(M_tot):
            X_all[i] = series[i : i + self.T]
            Y_all[i] = series[i + self.T : i + self.T + self.S]

        X_tr, Y_tr = X_all[:M_tr], Y_all[:M_tr]
        X_te, Y_te = X_all[te_start:], Y_all[te_start:]
        return X_tr, Y_tr, X_te, Y_te

    def oracle_predict_one_step(self, X: np.ndarray) -> np.ndarray:
        """Exact Bayes-optimal 1-step forecast E[X_t | X_{t-1}] for X of shape (M, T, N)."""
        x_last = X[:, -1, :]  # (M, N)
        f_last = np.tanh(self.kappa * x_last) @ self.s / self.N  # (M,)
        y_hat = self.alpha * x_last + self.beta * f_last[:, None] * self.s[None, :]
        return y_hat[:, None, :]  # (M, 1, N)
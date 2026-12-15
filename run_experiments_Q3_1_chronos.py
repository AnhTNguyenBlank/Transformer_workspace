import os
import time
import warnings
import psutil
import argparse
import numpy as np
import tensorflow as tf
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning

from src.models import Chronos_2_rep
from src.support import Data_Generator_chronos_VAR


def build_parser():
    p = argparse.ArgumentParser()
    # reproducibility
    p.add_argument('--data_seed', type=int, default=42, help='seed for the VAR series and noise')
    p.add_argument('--init_seed', type=int, default=0, help='seed for weight init and batch shuffling')
    # data
    p.add_argument('--case', type=str, default='dependent', choices=['dependent', 'var_dependent'])
    p.add_argument('--N', type=int, default=50, help='number of variates')
    p.add_argument('--lam', type=float, default=0.75, help='factor loading magnitude |lambda_j|')
    p.add_argument('--lambda_mode', type=str, default='same',
                   choices=['same', 'balanced', 'imbalanced'])
    p.add_argument('--neg_frac', type=float, default=0.2,
                   help='fraction of negative loadings when lambda_mode=imbalanced')
    p.add_argument('--n_samples', type=int, default=10000, help='series length after burn-in')
    p.add_argument('--lookback', type=int, default=20, help='T')
    p.add_argument('--patch_len', type=int, default=5, help='L_p (T must be divisible by L_p)')
    p.add_argument('--horizon', type=int, default=3, help='S')
    p.add_argument('--ar_type', type=str, default='R2', choices=['R1', 'R2', 'R3', 'R4', 'R5'])
    p.add_argument('--ar_order', type=int, default=5, help='p')
    p.add_argument('--burn_in', type=int, default=2000)
    p.add_argument('--sigma', type=float, default=1.0)
    p.add_argument('--train_size', type=float, default=0.8)
    # model
    p.add_argument('--model', type=str, default='Chronos_2_standard',
                   choices=['Chronos_2_standard', 'Chronos_2_pooling', 'linear', 'linear_ridge', 'linear_lasso'])
    p.add_argument('--n_blocks', type=int, default=1, help='number of (Time -> Group) blocks')
    p.add_argument('--n_heads', type=int, default=1, help='h')
    p.add_argument('--d_k', type=int, default=64)
    p.add_argument('--d_v', type=int, default=64)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--use_norm', action='store_true', help='enable LayerNorm')
    # training
    p.add_argument('--lr', type=float, default=5e-3)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=None,
                   help='default None uses min(1024, max(32, n_samples // 25))')
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--val_split', type=float, default=0.1)
    p.add_argument('--verbose', type=int, default=0)
    return p


def _fit_predict_linear_ols(X_train, Y_train, X_test):
    M_tr, T, N = X_train.shape
    _, S, _ = Y_train.shape
    M_te = X_test.shape[0]

    X_tr = X_train.reshape(M_tr, T * N).astype(np.float64)
    Y_tr = Y_train.reshape(M_tr, S * N).astype(np.float64)
    A_tr = np.c_[np.ones(M_tr, dtype=np.float64), X_tr]

    t0 = time.perf_counter()
    W, *_ = np.linalg.lstsq(A_tr, Y_tr, rcond=None)
    train_time_sec = time.perf_counter() - t0

    X_te = X_test.reshape(M_te, T * N).astype(np.float64)
    A_te = np.c_[np.ones(M_te, dtype=np.float64), X_te]
    y_pred = (A_te @ W).reshape(M_te, S, N).astype(np.float32)

    return y_pred, train_time_sec, int(W.size)


def _fit_predict_linear_ridge(X_train, Y_train, X_test, val_split=0.1,
                              alphas=None):
    if alphas is None:
        alphas = np.logspace(-1, 5, 13)

    M_tr, T, N = X_train.shape
    _, S, _ = Y_train.shape
    M_te = X_test.shape[0]
    d = T * N + 1

    X_tr = X_train.reshape(M_tr, T * N).astype(np.float64)
    Y_tr = Y_train.reshape(M_tr, S * N).astype(np.float64)
    A_tr = np.c_[np.ones(M_tr, dtype=np.float64), X_tr]

    # Chronological train/val split matching Keras validation_split
    split = int(M_tr * (1.0 - val_split))
    A_sub, Y_sub = A_tr[:split], Y_tr[:split]
    A_val, Y_val = A_tr[split:], Y_tr[split:]

    reg = np.eye(d, dtype=np.float64)
    reg[0, 0] = 0.0  # do not penalize intercept

    t0 = time.perf_counter()
    AtA_sub = A_sub.T @ A_sub
    AtY_sub = A_sub.T @ Y_sub

    best_alpha = float(alphas[0])
    best_val_mse = np.inf
    for alpha in alphas:
        W_cand = np.linalg.solve(AtA_sub + float(alpha) * reg, AtY_sub)
        val_mse = float(np.mean((A_val @ W_cand - Y_val) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = float(alpha)

    # Refit on full training split using selected alpha
    AtA_full = A_tr.T @ A_tr
    AtY_full = A_tr.T @ Y_tr
    W = np.linalg.solve(AtA_full + best_alpha * reg, AtY_full)
    train_time_sec = time.perf_counter() - t0

    X_te = X_test.reshape(M_te, T * N).astype(np.float64)
    A_te = np.c_[np.ones(M_te, dtype=np.float64), X_te]
    y_pred = (A_te @ W).reshape(M_te, S, N).astype(np.float32)

    return y_pred, train_time_sec, int(W.size), best_alpha


def _fit_predict_linear_lasso(X_train, Y_train, X_test, val_split=0.1,
                              alphas=None, max_iter=2000, tol=1e-3):
    if alphas is None:
        alphas = np.logspace(-3, 0, 7)

    M_tr, T, N = X_train.shape
    _, S, _ = Y_train.shape
    M_te = X_test.shape[0]

    X_tr = X_train.reshape(M_tr, T * N).astype(np.float64)
    Y_tr = Y_train.reshape(M_tr, S * N).astype(np.float64)
    X_te = X_test.reshape(M_te, T * N).astype(np.float64)

    # Chronological train/val split matching Keras validation_split
    split = int(M_tr * (1.0 - val_split))
    X_sub, Y_sub = X_tr[:split], Y_tr[:split]
    X_val, Y_val = X_tr[split:], Y_tr[split:]

    # Sort descending for warm-started coordinate descent
    sorted_alphas = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]

    t0 = time.perf_counter()
    best_alpha = float(sorted_alphas[0])
    best_val_mse = np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cand = Lasso(alpha=best_alpha, fit_intercept=True, precompute=True,
                     max_iter=max_iter, tol=tol, warm_start=True)
        for alpha in sorted_alphas:
            cand.set_params(alpha=float(alpha))
            cand.fit(X_sub, Y_sub)
            val_pred = cand.predict(X_val).reshape(Y_val.shape)
            val_mse = float(np.mean((val_pred - Y_val) ** 2))
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_alpha = float(alpha)

        # Refit on full training split using selected alpha
        model = Lasso(alpha=best_alpha, fit_intercept=True, precompute=True,
                      max_iter=max_iter, tol=tol)
        model.fit(X_tr, Y_tr)

    train_time_sec = time.perf_counter() - t0

    y_pred = model.predict(X_te).reshape(M_te, S, N).astype(np.float32)
    n_params = int((T * N + 1) * (S * N))
    return y_pred, train_time_sec, n_params, best_alpha


def run(args):
    assert args.lookback % args.patch_len == 0, "lookback T must be divisible by patch_len L_p"
    batch_size = args.batch_size if args.batch_size is not None else min(1024, max(32, args.n_samples // 25))

    # Data (VAR(p) DGP)
    gen = Data_Generator_chronos_VAR(
        initial_rho=None,
        T=args.lookback,
        S=args.horizon,
        n=args.n_samples,
        burn_in=args.burn_in,
        sigma=args.sigma,
        train_size=args.train_size,
        N=args.N,
        lam=args.lam,
        lambda_mode=args.lambda_mode,
        neg_frac=args.neg_frac,
        seed=args.data_seed,
        p=args.ar_order,
    )
    X_train, Y_train, X_test, Y_test = gen.generate(args.ar_type)

    ridge_alpha = None
    lasso_alpha = None
    if args.model == 'linear':
        y_pred, train_time_sec, n_params = _fit_predict_linear_ols(X_train, Y_train, X_test)
        epochs_run = 1
        gpu_peak_mb = 0.0
        cpu_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    elif args.model == 'linear_ridge':
        y_pred, train_time_sec, n_params, ridge_alpha = _fit_predict_linear_ridge(
            X_train, Y_train, X_test, val_split=args.val_split
        )
        epochs_run = 1
        gpu_peak_mb = 0.0
        cpu_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    elif args.model == 'linear_lasso':
        y_pred, train_time_sec, n_params, lasso_alpha = _fit_predict_linear_lasso(
            X_train, Y_train, X_test, val_split=args.val_split
        )
        epochs_run = 1
        gpu_peak_mb = 0.0
        cpu_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    else:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.init_seed)

        grp_mode_map = {
            'Chronos_2_standard': 'standard',
            'Chronos_2_pooling': 'pooling',
        }
        grp_mode = grp_mode_map[args.model]

        model = Chronos_2_rep(
            S=args.horizon,
            L_p=args.patch_len,
            h=args.n_heads,
            d_k=args.d_k,
            d_v=args.d_v,
            n_blocks=args.n_blocks,
            rate=args.dropout,
            use_norm=args.use_norm,
            grp_mode=grp_mode,
            M=None,
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(args.lr),
            loss="mse",
            metrics=["mae"],
            jit_compile=True,
            steps_per_execution=32,
        )
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience,
                restore_best_weights=True, verbose=0, min_delta=1e-8
            ),
        ]

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            tf.config.experimental.reset_memory_stats('GPU:0')

        t0 = time.perf_counter()
        history = model.fit(
            X_train, Y_train,
            validation_split=args.val_split,
            epochs=args.epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=args.verbose,
        )
        train_time_sec = time.perf_counter() - t0
        epochs_run = len(history.history['loss'])
        n_params = int(model.count_params())
        gpu_peak_mb = (
            tf.config.experimental.get_memory_info('GPU:0')['peak'] / (1024 ** 2)
            if gpus else 0.0
        )
        cpu_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        y_pred = model.predict(X_test, batch_size=batch_size, verbose=0)

    # Evaluate
    mse_all = float(np.mean((Y_test - y_pred) ** 2))
    mse_focal = float(np.mean((Y_test[:, :, 0] - y_pred[:, :, 0]) ** 2))
    mae_all = float(np.mean(np.abs(Y_test - y_pred)))
    mae_focal = float(np.mean(np.abs(Y_test[:, :, 0] - y_pred[:, :, 0])))

    pos_mask = gen.M[:, 0] > 0.5
    mse_pos = float(np.mean((Y_test[:, :, pos_mask] - y_pred[:, :, pos_mask]) ** 2))
    if gen.M.shape[1] > 1:
        neg_mask = gen.M[:, 1] > 0.5
        mse_neg = float(np.mean((Y_test[:, :, neg_mask] - y_pred[:, :, neg_mask]) ** 2))
    else:
        mse_neg = None

    is_linear = args.model in ('linear', 'linear_ridge', 'linear_lasso')
    return {
        'case': args.case,
        'lambda_mode': args.lambda_mode,
        'lam': args.lam,
        'neg_frac': args.neg_frac if args.lambda_mode == 'imbalanced' else None,
        'N_eff': gen.N_eff,
        'data_seed': args.data_seed,
        'init_seed': args.init_seed,
        'n_samples': args.n_samples,
        'ar_type': args.ar_type,
        'model': args.model,
        'n_blocks': 0 if is_linear else args.n_blocks,
        'n_heads': 0 if is_linear else args.n_heads,
        'batch_size': batch_size,
        'epochs_run': epochs_run,
        'train_time_sec': train_time_sec,
        'sec_per_epoch': train_time_sec / max(epochs_run, 1),
        'mse_all': mse_all,
        'mse_pos': mse_pos,
        'mse_neg': mse_neg,
        'mse_focal': mse_focal,
        'mae_all': mae_all,
        'mae_focal': mae_focal,
        'n_params': n_params,
        'ridge_alpha': ridge_alpha,
        'lasso_alpha': lasso_alpha,
        'gpu_peak_mb': gpu_peak_mb,
        'cpu_rss_mb': cpu_rss_mb,
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == '__main__':
    main()
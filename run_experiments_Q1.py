import tensorflow as tf

from src.models import *
from src.support import *
from src.evaluators import *

import argparse

def build_parser():
    p = argparse.ArgumentParser()
    # reproducibility
    p.add_argument('--data_seed', type=int, default=42, help='seed for the AR series (and R5 coefficients)')
    p.add_argument('--init_seed', type=int, default=0,  help='seed for weight init and batch shuffling')
    # data
    p.add_argument('--n_samples', type=int, default=10000, help='series length after burn-in')
    p.add_argument('--lookback', type=int, default=5, help='T')
    p.add_argument('--horizon', type=int, default=1, help='S')
    p.add_argument('--n_features', type=int, default=1, help='N')
    p.add_argument('--ar_type', type=str, default='R1', choices=['R1', 'R2', 'R3', 'R4', 'R5'])
    p.add_argument('--ar_order', type=int, default=5, help='p; default None means p = lookback')
    p.add_argument('--burn_in', type=int, default=2000)
    p.add_argument('--sigma', type=float, default=1.0)
    p.add_argument('--train_size', type=float, default=0.8)
    # model
    p.add_argument('--model', type=str, default='A0', choices=['A0', 'A1', 'A1-h', 'full'],
                   help="'full' = attention + FFN block (model_type=None)")
    p.add_argument('--n_heads', type=int, default=1, help='h')
    p.add_argument('--n_layers', type=int, default=1, help='number of encoder blocks')
    p.add_argument('--d_k', type=int, default=5)
    p.add_argument('--d_v', type=int, default=5)
    p.add_argument('--d_ff', type=int, default=5)
    p.add_argument('--dropout', type=float, default=0)
    p.add_argument('--use_norm', action='store_true', help='enable LayerNorm (keep off for N = 1)')
    # training
    p.add_argument('--lr', type=float, default=5e-3)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--val_split', type=float, default=0.1)
    p.add_argument('--verbose', type=int, default=0)
    return p

def run(args):

    # Data
    gen = Data_Generator(None, T=args.lookback, S=args.horizon, n=args.n_samples,
                        burn_in=args.burn_in, sigma=args.sigma,
                        train_size=args.train_size, seed=args.data_seed,   # <- data_seed
                        p=args.ar_order)
    X_train, Y_train, X_test, Y_test = gen.generate(args.ar_type)
    rho = gen.rho

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.init_seed)    

    # Model
    model_type = None if args.model == 'full' else args.model
    encoder = TSEncoder(
        N=args.n_features, S=args.horizon,
        h=args.n_heads, n=args.n_layers,
        d_k=args.d_k, d_v=args.d_v, d_ff=args.d_ff,
        rate=args.dropout, use_norm=args.use_norm,
        model_type=model_type,
    )

    # Train
    encoder.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                    loss="mse",
                    metrics=["mae"],
                    jit_compile=True,
                    steps_per_execution=32)
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                            patience=5, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                        restore_best_weights=True, verbose=0, min_delta=1e-8),
    ]
    history = encoder.fit(X_train, Y_train,
                          validation_split=args.val_split,   # last fraction of X_train, chronological
                          epochs=args.epochs, batch_size=args.batch_size,
                          callbacks=callbacks, verbose=args.verbose)

    # Evaluate
    ev = Evaluator_H0(encoder, rho, X_train, Y_train, X_test, Y_test)
    metrics, arrays = ev.evaluate()
    return {'data_seed': args.data_seed, 'init_seed': args.init_seed,
            'n_samples': args.n_samples, 'ar_type': args.ar_type,
            'model': args.model, 'n_heads': args.n_heads,
            'epochs_run': len(history.history['loss']), **metrics}, arrays

def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)

if __name__ == '__main__':
    main()
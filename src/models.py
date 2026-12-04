import tensorflow as tf

class AddNormalization(tf.keras.layers.Layer):
    '''
    Residual connection with optional layer normalization: out = Norm(x + sublayer_x).

    Parameters
    ----------
    use_norm : bool, default False
        If True, apply LayerNormalization over the last axis after the addition.
        If False, return the plain residual sum x + sublayer_x.

    Call arguments
    --------------
    x          : tensor (batch, T, d_model), input to the sublayer (residual branch).
    sublayer_x : tensor (batch, T, d_model), output of the sublayer (attention or FFN).
    '''
    def __init__(self, use_norm=False, **kwargs):
        super().__init__(**kwargs)
        self.use_norm = use_norm
        self.layer_norm = tf.keras.layers.LayerNormalization() if use_norm else None

    def call(self, x, sublayer_x):
        add = x + sublayer_x
        return self.layer_norm(add) if self.use_norm else add

class FeedForward(tf.keras.layers.Layer):
    '''
    Position-wise feed-forward network: Dense(d_model)(ReLU(Dense(d_ff)(x))),
    applied independently to each time step.

    Parameters
    ----------
    d_ff    : int, hidden width of the first Dense layer.
    d_model : int, output width; must equal the last dim of the input so the
              residual connection in EncoderLayer can be added.
    '''
    def __init__(self, d_ff, d_model, **kwargs):
        super().__init__(**kwargs)
        self.fully_connected1 = tf.keras.layers.Dense(d_ff)
        self.fully_connected2 = tf.keras.layers.Dense(d_model)
        self.activation = tf.keras.layers.ReLU()

    def call(self, x):
        return self.fully_connected2(self.activation(self.fully_connected1(x)))

class EncoderLayer(tf.keras.layers.Layer):
    '''
    One encoder block: multi-head self-attention -> dropout -> add(&norm)
                       -> feed-forward -> dropout -> add(&norm).

    Parameters
    ----------
    h        : int, number of attention heads.
    d_k      : int, per-head dimension of the query/key projections
               (scores are computed in this space, scaled by 1/sqrt(d_k)).
    d_v      : int, per-head dimension of the value projection.
    d_model  : int, model width = last dim of the input x. Here there is no input
               embedding, so d_model = N (number of features); for univariate, d_model = 1.
    d_ff     : int, hidden width of the feed-forward sublayer.
    rate     : float, dropout rate applied to the attention output and the FFN output.
    use_norm : bool, default False, whether AddNormalization applies LayerNorm.
               NOTE: with d_model = 1, LayerNorm over the last axis normalizes a single
               value, so the output collapses to the learned bias (all signal is lost).
               Keep use_norm=False for the univariate case.
    model_type: string, default None, use to control the variants of models for different hypothesis testing (check the experiment set ups doc)
                values in ['A0', 'A1', 'A1-h', (added later)]

    Call arguments
    --------------
    x        : tensor (batch, T, d_model), T = lookback length; each time step is a token.
    training : bool, enables dropout.

    Returns
    -------
    tensor (batch, T, d_model)
    '''
    def __init__(self, h, d_k, d_v, d_model, d_ff, rate, 
                 use_norm=False,
                 model_type = None, **kwargs):
        super().__init__(**kwargs)
        self.multihead_attention = tf.keras.layers.MultiHeadAttention(num_heads=h, key_dim=d_k, value_dim=d_v)
        self.dropout1 = tf.keras.layers.Dropout(rate)                        
        self.add_norm1 = AddNormalization(use_norm)
        self.feed_forward = FeedForward(d_ff, d_model)
        self.dropout2 = tf.keras.layers.Dropout(rate)
        self.add_norm2 = AddNormalization(use_norm)
        self.model_type = model_type

    def call(self, x, training=False):
        attn = self.multihead_attention(query=x, value=x, key=x, training=training)  
        if self.model_type == 'A0':
            return(attn)
        z = self.add_norm1(x, self.dropout1(attn, training=training))                 
        if self.model_type in ('A1', 'A1-h'):
            return(z)
        f = self.feed_forward(z)
        f = self.add_norm2(z, self.dropout2(f, training=training))                                  
        if self.model_type is None:
            return(f)          

class TSEncoder(tf.keras.Model):
    '''
    Encoder-only transformer for time-series forecasting:
    n stacked EncoderLayers -> Flatten -> Dense(S*N) -> Reshape(S, N).

    Parameters
    ----------
    N        : int, number of features (also used as d_model, since there is no embedding).
    S        : int, look-ahead (forecast horizon) length.
    h        : int, number of attention heads per layer.
    d_k      : int, per-head query/key dimension.
    d_v      : int, per-head value dimension.
    d_ff     : int, hidden width of each feed-forward sublayer.
    n        : int, number of stacked encoder layers (1 in your experiments).
    rate     : float, dropout rate inside each encoder layer.
    use_norm : bool, default False, LayerNorm in the residual blocks (see EncoderLayer note).
    model_type: string, default None, use to control the variants of models for different hypothesis testing (check the experiment set ups doc)
                values in ['A0', 'A1', 'A1-h', (added later)]

    Call arguments
    --------------
    x        : tensor (batch, T, N), T = lookback length.
    training : bool, enables dropout.

    Returns
    -------
    tensor (batch, S, N), the S-step-ahead forecast.

    NOTE: the Flatten + Dense head is a full linear map over all T*N encoder outputs,
    so it can learn the AR coefficients on its own. When comparing attention scores
    with the true AR coefficients/correlations, keep in mind the head may absorb
    part of the mapping.
    '''
    def __init__(self, N, S, h, d_k, d_v, d_ff, n, rate, use_norm=False, model_type = None, **kwargs):
        super().__init__(**kwargs)
        self.layers_ = [EncoderLayer(h, d_k, d_v, N, d_ff, rate, use_norm, model_type) for _ in range(n)]
        self.flatten = tf.keras.layers.Flatten()
        self.head = tf.keras.layers.Dense(S * N)
        self.reshape = tf.keras.layers.Reshape((S, N))

    def call(self, x, training=False):
        for layer in self.layers_:
            x = layer(x, training=training)
        return self.reshape(self.head(self.flatten(x)))

class TimeAttention_Layer(tf.keras.layers.Layer):
    '''
    Within-variate time self-attention across P patches of length L_p,
    with weights shared across all N variates.

    Input / Output shape: (batch, N, P, L_p)
    '''
    def __init__(self, h, d_k, d_v, rate=0.0, use_norm=False, **kwargs):
        super().__init__(**kwargs)
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=h, key_dim=d_k, value_dim=d_v
        )
        self.dropout = tf.keras.layers.Dropout(rate)
        self.add_norm = AddNormalization(use_norm=use_norm)

    def call(self, x, training=False):
        shape = tf.shape(x)
        batch, N, P, L_p = shape[0], shape[1], shape[2], shape[3]

        x_flat = tf.reshape(x, (batch * N, P, L_p))
        attn = self.mha(query=x_flat, value=x_flat, key=x_flat, training=training)
        u_flat = self.add_norm(x_flat, self.dropout(attn, training=training))
        return tf.reshape(u_flat, (batch, N, P, L_p))

class GrpAttention_Layer(tf.keras.layers.Layer):
    '''
    Cross-variate group self-attention at each patch p across N variates,
    with weights shared across all P patches.

    grp_mode : str
        - 'standard' : standard N x N softmax group attention.
        - 'identity' : A_grp = I_N (skips Q, K, and N x N softmax; applies W_V W_O directly).
        - 'pooling'  : A_grp = (1/N) 1 1^T (uniform cross-variate mean pooling before W_V W_O).
        - 'bundled'  : B x B reduced attention via M (N, B) and D_C = M^T M:
                       U_bar = D_C^{-1} M^T U, Z = U + M Attn(U_bar).

    Input / Output shape: (batch, P, N, L_p)
    '''
    def __init__(self, h, d_k, d_v, L_p, rate=0.0, use_norm=False,
                 grp_mode='standard', M=None, **kwargs):
        super().__init__(**kwargs)
        self.grp_mode = grp_mode
        self.dropout = tf.keras.layers.Dropout(rate)
        self.add_norm = AddNormalization(use_norm=use_norm)

        if grp_mode in ('standard', 'bundled'):
            self.mha = tf.keras.layers.MultiHeadAttention(
                num_heads=h, key_dim=d_k, value_dim=d_v
            )
        elif grp_mode in ('identity', 'pooling'):
            # Skips Q, K, and N x N softmax; applies shared W_V W_O directly
            self.proj_v = tf.keras.layers.Dense(h * d_v, use_bias=True)
            self.proj_o = tf.keras.layers.Dense(L_p, use_bias=True)
        else:
            raise ValueError(f"Unknown grp_mode: {grp_mode}")

        if grp_mode == 'bundled':
            assert M is not None, "Membership matrix M (N, B) is required for grp_mode='bundled'."
            M_tf = tf.cast(M, tf.float32)                                    # (N, B)
            col_sums = tf.reduce_sum(M_tf, axis=0, keepdims=True)            # (1, B)
            self.M = tf.constant(M_tf)                                       # (N, B)
            self.D_inv_MT = tf.constant(tf.transpose(M_tf / col_sums))       # (B, N)

    def call(self, u, training=False):
        shape = tf.shape(u)
        batch, P, N, L_p = shape[0], shape[1], shape[2], shape[3]
        u_flat = tf.reshape(u, (batch * P, N, L_p))

        if self.grp_mode == 'standard':
            attn = self.mha(query=u_flat, value=u_flat, key=u_flat, training=training)

        elif self.grp_mode == 'identity':
            attn = self.proj_o(self.proj_v(u_flat))

        elif self.grp_mode == 'pooling':
            u_mean = tf.reduce_mean(u_flat, axis=1, keepdims=True)           # (batch*P, 1, L_p)
            attn_mean = self.proj_o(self.proj_v(u_mean))                     # (batch*P, 1, L_p)
            attn = tf.tile(attn_mean, [1, N, 1])                             # (batch*P, N, L_p)

        elif self.grp_mode == 'bundled':
            u_bar = tf.einsum('bn,pnl->pbl', self.D_inv_MT, u_flat)          # (batch*P, B, L_p)
            attn_bar = self.mha(query=u_bar, value=u_bar, key=u_bar, training=training)
            attn = tf.einsum('nb,pbl->pnl', self.M, attn_bar)                # (batch*P, N, L_p)

        z_flat = self.add_norm(u_flat, self.dropout(attn, training=training))
        return tf.reshape(z_flat, (batch, P, N, L_p))

class Chronos_2_rep(tf.keras.Model):
    '''
    Stripped-down multivariate Chronos-2 replicate (Section 3 & 5):
      Non-overlapping patching -> n_blocks x [TimeAttention -> GrpAttention]
      -> Shared per-variate linear readout W_S (T -> S).

    Parameters
    ----------
    S        : int, forecast horizon length.
    L_p      : int, patch length (T must be divisible by L_p).
    h        : int, number of attention heads.
    d_k      : int, per-head query/key dimension.
    d_v      : int, per-head value dimension.
    n_blocks : int, number of stacked (Time -> Group) blocks (e.g. 1 or 3).
    rate     : float, dropout rate.
    use_norm : bool, default False, LayerNorm in residual connections.
    grp_mode : str, 'standard', 'identity', 'pooling', or 'bundled'.
    M        : np.ndarray (N, B) or None, required when grp_mode='bundled'.

    Call arguments
    --------------
    x : tensor (batch, T, N)

    Returns
    -------
    tensor (batch, S, N)
    '''
    def __init__(self, S, L_p, h, d_k, d_v, n_blocks=1, rate=0.0,
                 use_norm=False, grp_mode='standard', M=None, **kwargs):
        super().__init__(**kwargs)
        self.S = S
        self.L_p = L_p
        self.n_blocks = n_blocks
        self.grp_mode = grp_mode

        self.time_layers = [
            TimeAttention_Layer(h, d_k, d_v, rate=rate, use_norm=use_norm)
            for _ in range(n_blocks)
        ]
        self.grp_layers = [
            GrpAttention_Layer(h, d_k, d_v, L_p=L_p, rate=rate,
                               use_norm=use_norm, grp_mode=grp_mode, M=M)
            for _ in range(n_blocks)
        ]
        self.head = tf.keras.layers.Dense(S)                                 # shared W_S: T -> S

    def call(self, x, training=False):
        shape = tf.shape(x)
        batch, T, N = shape[0], shape[1], shape[2]
        P = T // self.L_p

        # Step 0: Patching (batch, T, N) -> (batch, N, P, L_p)
        h = tf.transpose(x, perm=[0, 2, 1])                                  # (batch, N, T)
        h = tf.reshape(h, (batch, N, P, self.L_p))                           # (batch, N, P, L_p)

        # Steps 1-2: Alternating Time and Group Attention
        for time_layer, grp_layer in zip(self.time_layers, self.grp_layers):
            u = time_layer(h, training=training)                             # (batch, N, P, L_p)
            u_t = tf.transpose(u, perm=[0, 2, 1, 3])                         # (batch, P, N, L_p)
            z_t = grp_layer(u_t, training=training)                          # (batch, P, N, L_p)
            h = tf.transpose(z_t, perm=[0, 2, 1, 3])                         # (batch, N, P, L_p)

        # Step 3: Unpatch & shared per-variate readout (batch, N, T) -> (batch, S, N)
        z = tf.reshape(h, (batch, N, T))
        y_hat = self.head(z)                                                 # (batch, N, S)
        return tf.transpose(y_hat, perm=[0, 2, 1])                           # (batch, S, N)
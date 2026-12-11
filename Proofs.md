# Same-Loading Regime: Model Forms, MSE Risk, and Risk Gap

Summary of the 1-block multivariate (`MV`) Chronos-2 comparison between `Chronos_2_pooling` and `Chronos_2_standard` under identical loadings ($\lambda_1 = \dots = \lambda_N = \lambda$):

$$
A_{\text{grp, pool}}^{(r)} = \frac{1}{N}\mathbf{1}\mathbf{1}^\top, \qquad A_{\text{grp, std}}^{(r)} = \mathrm{softmax}\!\left(\frac{\tilde{U}^{(p)} W_{QK,\text{grp}}^{(r)} \tilde{U}^{(p)\top}}{\sqrt{d_k}}\right).
$$

## 1. Model Forms Under Identical Loadings (`same` $\lambda$)

### Data-Generating Process & Post-Time-Attention Split

Assume the shared-latent-factor model:

$$
X_{t,v} = f(z_t, \eta_{t,v}), \qquad \eta_{:,1}, \dots, \eta_{:,N} \text{ i.i.d. across } v \text{ and } \perp z_{1:T}.
$$

Because time self-attention applies the same deterministic map $\Phi_{\text{time}}$ independently to each variate $v \in \{1, \dots, N\}$, the post-time-attention patch rows $U^{(1)}_{p,:}, \dots, U^{(N)}_{p,:} \in \mathbb{R}^{1 \times L_p}$ are conditionally i.i.d. given $z_{1:T}$ and admit the orthogonal decomposition:

$$
U^{(v)}_{p,:} = \mu_p(z) + e^{(v)}_p, \qquad \mu_p(z) := \mathbb{E}\!\left[U^{(v)}_{p,:} \mid z_{1:T}\right], \qquad \mathbb{E}\!\left[e^{(v)}_p \mid z_{1:T}\right] = 0,
$$

with shared conditional noise covariance $\mathrm{Cov}(e^{(v)}_p \mid z_{1:T}) = \Sigma_e(z)$ and mutual conditional independence across $v$ given $z_{1:T}$.

### Signal–Noise Separation in $\tilde{Z}^{(p)}_{i,:}$

For any row-stochastic group-attention matrix ($\sum_{v=1}^{N} A_{\text{grp}, iv}^{(r)} = 1$), substituting $U^{(v)}_{p,:} = \mu_p(z) + e^{(v)}_p$ cancels $A_{\text{grp}, iv}^{(r)}$ from the signal term:

$$
\tilde{Z}^{(p)}_{i,:} = \underbrace{\mu_p(z)\!\left(I_{L_p} + \sum_{r=1}^{m} W_{VO,\text{grp}}^{(r)}\right)}_{\mathcal{S}_p(z)\;\text{(identical across models)}} \;+\; \underbrace{e^{(i)}_p + \sum_{r=1}^{m} \delta^{(r)}_{p,i}\, W_{VO,\text{grp}}^{(r)}}_{\mathcal{E}^{(p)}_i\;\text{(model-dependent noise)}},
$$

where the cross-channel noise aggregate $\delta^{(r)}_{p,i} \in \mathbb{R}^{1 \times L_p}$ is:

* **`Chronos_2_pooling`:** $\delta^{(r)}_{p,i} = \bar{e}_p := \frac{1}{N}\sum_{v=1}^{N} e^{(v)}_p$, satisfying $\mathbb{E}[\bar{e}_p \mid z_{1:T}] = 0$ and $\mathrm{Cov}(\bar{e}_p \mid z_{1:T}) = \frac{1}{N}\Sigma_e(z)$.

* **`Chronos_2_standard`:** $\delta^{(r)}_{p,i} = \sum_{v=1}^{N} A_{\text{grp}, iv}^{(r)}(\tilde{U}^{(p)})\, e^{(v)}_p$.

### Unpatched Forecast $\hat{y}_i$ With Shared Readout $W_S$

Partitioning the shared readout $W_S \in \mathbb{R}^{T \times S}$ into $P$ patch blocks $W_{S,1}, \dots, W_{S,P} \in \mathbb{R}^{L_p \times S}$ and applying $\hat{y}_i = W_S^\top z_i$ gives:

$$
\hat{y}_i = g(z) + \xi_i,
$$

where:

$$
g(z) := \sum_{p=1}^{P} W_{S,p}^\top \left(I_{L_p} + \sum_{r=1}^{m} W_{VO,\text{grp}}^{(r)\top}\right)\mu_p(z)^\top \in \mathbb{R}^S,
$$

$$
\xi_i := \sum_{p=1}^{P} W_{S,p}^\top e^{(i)\top}_p + \sum_{p=1}^{P}\sum_{r=1}^{m} W_{S,p}^\top W_{VO,\text{grp}}^{(r)\top} \delta^{(r)\top}_{p,i} \in \mathbb{R}^S.
$$

## 2. MSE Risk for Each Model

By channel exchangeability and permutation equivariance of both architectures, the population MSE risk reduces to variate $1$:

$$
L = \frac{1}{N}\sum_{i=1}^{N} \mathbb{E}\Vert{}y_i - \hat{y}_i\Vert{}_2^2 = \mathbb{E}\Vert{}y_1 - \hat{y}_1\Vert{}_2^2.
$$

Conditioning on $z_{1:T}$ with $y_1^* := \mathbb{E}[y_1 \mid z_{1:T}]$ (using $y_1 \perp \hat{y}_1 \mid z_{1:T}$ and the fact that $g(z)$ is deterministic given $z_{1:T}$) yields:

$$
L = \underbrace{\mathbb{E}\Vert{}y_1 - y_1^*\Vert{}_2^2}_{\sigma_{\text{irr}}^2} + \underbrace{\mathbb{E}\big\Vert{}(y_1^* - g(z)) - \mathbb{E}[\xi_1 \mid z_{1:T}]\big\Vert{}_2^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\big[\mathrm{tr}\,\mathrm{Cov}(\xi_1 \mid z_{1:T})\big]}_{\text{Cond. Var}}.
$$

* **`Chronos_2_pooling`:** Since $\mathbb{E}[\xi_{1,\text{pool}} \mid z_{1:T}] = 0$,

  $$
  L_{\text{pool}} = \sigma_{\text{irr}}^2 + \mathbb{E}\Vert{}y_1^* - g(z)\Vert{}_2^2 + \mathbb{E}\big[\mathrm{tr}\,\mathrm{Cov}(\xi_{1,\text{pool}} \mid z_{1:T})\big].
  $$

* **`Chronos_2_standard`:** Defining the noise-induced conditional bias

  $$
  b(z) := \mathbb{E}[\xi_{1,\text{std}} \mid z_{1:T}] = \sum_{p=1}^{P}\sum_{r=1}^{m} W_{S,p}^\top W_{VO,\text{grp}}^{(r)\top}\, \mathbb{E}\!\left[\delta^{(r)\top}_{p,1} \mid z_{1:T}\right],
  $$

  the risk is:

  $$
  L_{\text{std}} = \sigma_{\text{irr}}^2 + \mathbb{E}\big\Vert{}(y_1^* - g(z)) - b(z)\big\Vert{}_2^2 + \mathbb{E}\big[\mathrm{tr}\,\mathrm{Cov}(\xi_{1,\text{std}} \mid z_{1:T})\big].
  $$

## 3. Exact Risk Gap ($L_{\text{std}} - L_{\text{pool}}$)

For shared parameters $(W_{\text{time}}, W_{VO,\text{grp}}, W_S)$, subtracting $L_{\text{pool}}$ from $L_{\text{std}}$ cancels $\sigma_{\text{irr}}^2$ and yields:

$$
L_{\text{std}} - L_{\text{pool}} = \underbrace{\mathbb{E}\Vert{}b(z)\Vert{}_2^2 - 2\,\mathbb{E}\big[\langle y_1^* - g(z),\, b(z)\rangle\big]}_{\Delta\,\text{Bias}^2} + \underbrace{\mathbb{E}\Big[\mathrm{tr}\,\mathrm{Cov}(\xi_{1,\text{std}} \mid z_{1:T}) - \mathrm{tr}\,\mathrm{Cov}(\xi_{1,\text{pool}} \mid z_{1:T})\Big]}_{\Delta\,\text{Cond. Var}}.
$$

When the signal readout is calibrated ($g(z) = y_1^*$ or $y_1^* - g(z) \perp b(z)$), the cross-term vanishes and $\Delta\,\text{Bias}^2 = \mathbb{E}\Vert{}b(z)\Vert{}_2^2 \ge 0$.
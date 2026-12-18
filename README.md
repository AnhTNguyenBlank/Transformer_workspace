# Group Attention and Cross-Channel Dependence in Chronos-2: Research Summary

Working document synthesizing the research direction, relevant findings from *When Time Series Foundation Models Fail Under Cross-Channel Dependence*, the 1-block multivariate (`MV`) functional form of Chronos-2, and how increasing covariate count $N$ affects the group-attention matrices $A_{\text{grp}}$.

---

## 0. Research Path

### Core Question

How does **group self-attention** in multivariate time-series foundation models (specifically Chronos-2) actually mediate cross-channel dependence, and when does learned softmax weighting help versus hurt compared to simpler baselines?

### Foundations & Guiding Intuition

1. **Univariate Jacobian Decomposition Baseline (`experiment_summary.md`):**
   * In a stripped-down 1-block univariate transformer on $\mathrm{AR}(p)$ data, the total input-to-output Jacobian splits into a **residual route** ($W_S^\top$) and an **attention route** ($W_S^\top J_A$), where $J_A$ further decomposes into:
     * **Value part ($A$):** where attention places weight on average.
     * **Score part ($D \propto \partial A / \partial X$):** how attention weights move dynamically with the input.
   * This framework tests four sharp conditions: **Collapse** to the Bayes-optimal linear map $M$, **Compensation** by the readout head, **Non-identification** across initializations, and the $O_p(n^{-1/2})$ statistical **Rate**.
2. **Extension to Multivariate Group Attention (`MV` / In-Context Setup):**
   * In a multivariate axial architecture like Chronos-2, the effect of the input history $X \in \mathbb{R}^{T \times N}$ on the $S$-step-ahead forecast $\hat{Y} \in \mathbb{R}^{S \times N}$ flows through three mechanisms: the **direct residual**, **within-channel time self-attention**, and **cross-channel group self-attention**.
   * Crucially, for any variate $j \neq i$, there is **no direct residual or time-attention path** from variate $j$'s history $x_j$ to variate $i$'s $S$-step-ahead forecast $\hat{y}_i$—every cross-channel effect must pass through **group attention**. Group attention is therefore the primary object of study.
3. **Decision-Theoretic Framing (Three Weighting Regimes):**
   * Motivated by *Pooling Helps, Learned Weighting Hurts In-Context* and empirical failure modes of Chronos-2, group attention can be analyzed across three competing weighting operators:
     * **No group attention ($A_{\text{grp}} = I_N$):** channel-independent forecasting (Bayes-optimal when variates are mutually independent).
     * **Uniform pooling ($A_{\text{grp}} = \frac{1}{N}\mathbf{1}\mathbf{1}^\top$):** zero Score Jacobian ($D_{\text{grp}} = 0$), optimal for denoising dense homogeneous factor proxies, but vulnerable to dilution and duplication.
     * **Learned softmax routing ($A_{\text{grp}} = \mathrm{softmax}(QK^\top / \sqrt{d_k})$):** necessary in principle to filter out distractors and duplicates, yet prone to routing variance, noise chasing, and softmax dilution in practice.
4. **Bottom-Up Scaling Strategy:**
   * Start with a clean, mathematically tractable **1-block, $m$-head multivariate toy Chronos-2** (with $P$ patches, no future masking, no embeddings/positional encoding/LayerNorm/FFN) to derive exact Value-vs.-Score Jacobians and run controlled synthetic experiments.
   * Generalize from 1 block to multi-block pretrained checkpoints—specifically **`chronos-2-small`** (6 blocks, $d = 512$, 8 heads $\times$ 64, $L_p = 16$) and **`chronos-2`** (12 blocks, $d = 768$, $L_p = 16$)—using stop-gradient Jacobian probing (`A_grp.detach()`) to separate Value and Score contributions layer by layer.

---

## 1. Summary of *When Time Series Foundation Models Fail Under Cross-Channel Dependence*

The paper ([When Time Series Foundation Models Fail Under Cross-Channel Dependence | OpenReview](https://openreview.net/forum?id=As7cX3Irw8)) evaluates five time-series foundation models (including Chronos-2 and TimesFM-3) across four synthetic and real-data research questions (RQ1–RQ4) testing cross-channel dependence, channel scaling, conditioning interfaces, and covariate reliability.

### Input Conditioning Interfaces Tested

* **`MV` (Multivariate):** target and covariate histories passed jointly as multivariate channels; no future covariates supplied.
* **`PastCov`:** covariate history passed through the past-covariate slot (behaves identically to `MV` for Chronos-2).
* **`KC` (Known-Future Covariate):** covariate history plus its future continuation $X^+$ supplied in the known-future slot.

### Summary of Findings for Chronos-2 Across RQ1–RQ4

| RQ | Experimental Setup | Chronos-2 Result | Internal Diagnostic Clue |
| :--- | :--- | :--- | :--- |
| **RQ1: Delayed Events** | Sparse trigger in covariate affects target after lag $\tau$. | Strong gain at short lags ($\tau = 0 \text{ to } 16$: $46.8\% \to 34.2\%$), drops sharply around $\tau = 24$, and **collapses to $0.2\%$** once the trigger sits in history ($\tau \ge 32$). | At $\tau = 64$, a linear probe on target head input still achieves **AUROC $= 0.929$**; masking early block 2 drops gain by $68.9\%$ at $\tau = 16$ vs. $29.2\%$ at $\tau = 0$. |
| **RQ2: Shared Latent Factor (`MV` only)** | Hidden AR(1) latent $z_t$ ($\rho = 0.95$); target $Y_t = z_t + \epsilon_t / \sqrt{2}$; noisy proxies $X_{j,t} = 0.75 z_t + \sqrt{1 - 0.75^2}\,\eta_{j,t}$. Varies channel count $K$ across 4 panels. | Extracts signal for small $K$, then **degrades from $K = 4 \to 16$** even for informative independent channels. Both **duplicates** and **distractors** push MAE strictly worse than $K = 1$. | Under $K = 16$ distractors, target latent-state probe $R^2$ drops ($0.791 \to 0.768$). Under duplicates, probe $R^2$ is **nearly unchanged** even though forecast MAE worsens. |
| **RQ3: Conditioning Interface (Lagged Copy)** | $Y_t = \beta X_{t-L} + \sqrt{1 - \beta^2}\,\epsilon_t$ with $L \ge H$ so future $X^+$ carries **zero** predictive information. | **Strongest of all 5 TSFMs** under pure `MV` (at $\beta = 1$, MAE drops $0.804 \to 0.171$ at $L=8$ and $0.801 \to 0.323$ at $L=16$). Switching to `KC` is inconsistent (hurts at $\beta=1, L=8$) and leaks irrelevant future noise ($S_{\text{future}} \approx 0.15\text{--}0.16$). Under $\beta = 0$ (independent white noise), `MV` ($0.8053$) matches target-only `CI` ($0.8055$). | Pure `MV` probes recover source values with $R^2 = 0.903$ ($L=8$) and $0.666$ ($L=16$); lag-class recall $\ge 93.6\%$ for $L \le 16$, falling to $60.5\%$ ($L=32$) and $41.9\%$ ($L=64$). |
| **RQ4: Covariate Reliability (`KC`)** | Single covariate with clean history $X^-$ but degraded or self-predicted future $\hat{X}^+$. | Severe MAE spike under synthetic future-only noise ($1.259$ vs. $0.800$ stationary) and 80% coverage collapse ($79.0\% \to 45.2\%$). On real data (GFC17, KDD, Rossmann), **direct `MV` beats `MV` $\to$ `KC`** on both quantile loss (SQL) and 80% coverage, even after 100-sample trajectory propagation. | Clean history makes Chronos-2 overconfident in `KC`; confirms fixing native `MV` group attention is safer than predicted-future `KC` pipelines. |

### Detailed Breakdown of RQ2 (Figure 3 & Table 5 at $\rho = 0.95$)

Note that the y-axis ("Relative MAE change (%)") **flips sign** between panels (a)–(b) and panels (c)–(d):

* **(a) Direct latent ($z_{1:T}$ given directly):** MAE *reduction* vs. target-only (**higher = better**). Chronos-2 drops from target-only MAE $0.7957$ to $0.7600$.
* **(b) Independent ($K$ independent noisy proxies $X_{1:K}$):** MAE *reduction* vs. $K=1$, i.e., $100\frac{R(1) - R(K)}{R(1)}$ (**higher = better**). Chronos-2 improves at $K=1$ ($0.7786$) through $K=4$, then **reverses** by $K=16$ (MAE worsens to $0.7725$, capturing only $25.2\%$ of oracle gain), while the oracle and TimesFM-3 keep improving.
* **(c) Duplicate (1 noisy proxy copied $K$ times):** MAE *increase* vs. $K=1$, i.e., $100\frac{R(K) - R(1)}{R(1)}$ (**higher = worse**, ideal $= 0$). Chronos-2 degrades steadily to MAE $0.7865$ at $K=16$.
* **(d) Distractor (1 noisy proxy + $K-1$ irrelevant AR(1) series):** MAE *increase* vs. $K=1$ (**higher = worse**, ideal $= 0$). Chronos-2 degrades steadily to MAE $0.7896$ at $K=16$, whereas TimesFM-3 remains nearly flat around $0$.

**Takeaway on RQ2:** Chronos-2 *can* extract cross-channel signal in small, clean-to-noisy groups ($K = 1\text{--}4$), but its group attention **fails to aggregate evidence as $K$ grows** and **gets corrupted by redundant copies and persistent distractors**.

---

## 2. How This Paper Relates to the Research Path (`MV` Focus)

Focusing on pure **`MV` (history-only cross-channel dependence)**—setting aside `KC` (RQ3–RQ4) and treating delayed sparse triggers (RQ1) as a secondary lag-horizon constraint—RQ2 maps directly onto the research agenda:

1. **RQ2 Exposes the Exact Trade-Off Between Uniform Pooling, Zero Attention, and Learned Softmax:**
   * **RQ2-b (Independent proxies):** The Bayes-optimal cross-channel summary is **uniform averaging** ($\frac{1}{K}\sum_j X_{j,t}$), driving idiosyncratic noise down as $O(1/K)$. Chronos-2's learned softmax fails here ($K=4 \to 16$ reversal), supporting the *Pooling Helps* intuition that learned $Q/K$ weighting injects routing error where uniform pooling would denoise cleanly.
   * **RQ2-c (Duplicates) & RQ2-d (Distractors):** Conversely, uniform pooling ($\frac{1}{N}\mathbf{1}\mathbf{1}^\top$) *cannot* solve these panels either—it over-weights a duplicated proxy by $K/(K+1)$ and dilutes a single true signal among distractors by $1/K$. Learned weighting is theoretically required here, yet Chronos-2 fails on all three regimes—getting the worst of both worlds.
2. **Independent Covariates and the Role of Persistence $\rho$:**
   * When covariates are independent of the target, **no group attention ($A_{\text{grp}} = I_N$)** is Bayes-optimal.
   * Comparing RQ3's no-dependence control ($\beta = 0$, white noise: `CI` $= 0.8055$ vs. `MV` $= 0.8053$) against RQ2-d (15 independent persistent AR(1) distractors at $\rho = 0.95$: MAE rises from $0.7786 \to 0.7896$) shows that Chronos-2 does not fail merely because an independent channel exists. It fails when **channel count $K$** interacts with **temporal persistence $\rho$**, which produces spurious finite-sample correlation within 16-step patches.
   * *(Caveat when citing RQ2-d: the paper always retains 1 informative proxy alongside the $K-1$ distractors; it never runs a pure $K$-distractor control with zero informative channels.)*
3. **The "Information-Preserved, Forecast-Degraded" Gap:**
   * Under RQ2 duplicates, Chronos-2's linear probe $R^2$ for $z_t$ at the final target representation stays nearly unchanged while forecast MAE worsens by $+0.008$. Mis-weighted group attention does not necessarily erase latent signal; it can mis-scale or distort the residual update entering downstream blocks and the readout head.

---

## 3. Functional Form of 1-Block Chronos-2 (`MV`, $P$ Patches, No Future Masking)

To match the stripped-down analytical setup of `experiment_summary.md` for pure `MV` with fixed lookback $T$ and fixed horizon $S$, we drop future masking ($P_f = 0$), register tokens, input embeddings, positional encodings, LayerNorm, and FFN, and retain **1 encoder block with $m$ heads** ($r = 1, \dots, m$) and a **shared per-variate linear readout** $W_S$.

### Notation

| Symbol | Shape | Meaning |
| :--- | :--- | :--- |
| $X$ | $\mathbb{R}^{T \times N}$ | Input history window ($T = P L_p$ steps across $N$ variates; column $j$, denoted $x_j \in \mathbb{R}^T$, is the lookback history of variate $j$) |
| $P,\; L_p$ | scalars | Number of non-overlapping patches and patch length ($T = P L_p$; in Chronos-2, $L_p = 16$) |
| $X^{(j)}$ | $\mathbb{R}^{P \times L_p}$ | Patched history matrix for variate $j \in \{1, \dots, N\}$ |
| $U^{(j)}$ | $\mathbb{R}^{P \times L_p}$ | Post-time-attention matrix for variate $j$ |
| $\tilde{U}^{(p)}$ | $\mathbb{R}^{N \times L_p}$ | Cross-variate slice at patch index $p \in \{1, \dots, P\}$ |
| $W_{Q,\cdot}^{(r)}, W_{K,\cdot}^{(r)}$ | $\mathbb{R}^{L_p \times d_k}$ | Per-head query and key projections (shared across variates in time attn, across patches in group attn) |
| $W_{V,\cdot}^{(r)}, W_{O,\cdot}^{(r)}$ | $\mathbb{R}^{L_p \times d_v},\; \mathbb{R}^{d_v \times L_p}$ | Per-head value and output blocks, with $W_{VO,\cdot}^{(r)} = W_{V,\cdot}^{(r)} W_{O,\cdot}^{(r)} \in \mathbb{R}^{L_p \times L_p}$ |
| $W_S$ | $\mathbb{R}^{T \times S}$ | Shared temporal readout head applied independently to each variate |
| $Y,\; \hat{Y}$ | $\mathbb{R}^{S \times N}$ | $S$-step-ahead ground-truth future matrix and model forecast (column $j$, denoted $y_j, \hat{y}_j \in \mathbb{R}^S$, is the future target / forecast for variate $j$) |

### Step 0: Non-Overlapping Patching

Reshape each variate column $x_j \in \mathbb{R}^T$ into $P$ contiguous rows of length $L_p$:

$$
X^{(j)} = \begin{bmatrix} X_{1:L_p,\; j}^\top \\ X_{L_p+1:2L_p,\; j}^\top \\ \vdots \\ X_{(P-1)L_p+1:T,\; j}^\top \end{bmatrix} \in \mathbb{R}^{P \times L_p}, \qquad j = 1, \dots, N
$$

### Step 1: Time Self-Attention (Within Each Variate $j$, Across $P$ Patches)

Weights are shared across all $N$ variates (no cross-channel mixing occurs here). For each variate $j \in \{1, \dots, N\}$ and head $r \in \{1, \dots, m\}$:

$$
A_{\text{time}}^{(r)}\!\left(X^{(j)}\right) = \mathrm{softmax}\!\left(\frac{X^{(j)} W_{Q,\text{time}}^{(r)} W_{K,\text{time}}^{(r)\top} X^{(j)\top}}{\sqrt{d_k}}\right) \in \mathbb{R}^{P \times P}.
$$

Break down the form of $A_{\text{time}}^{(r)}$: the $(p,q)$ entry is

$$
A_{\text{time}, pq}^{(r)} = \dfrac{\exp\!\left\{\frac{1}{\sqrt{d_k}} X^\top_{(p-1)L_p + 1:pL_p,\; j} W_{QK,\text{time}}^{(r)} X_{(q-1)L_p + 1:qL_p,\; j}\right\}}{\sum_{l = 1}^P \exp\!\left\{\frac{1}{\sqrt{d_k}} X^\top_{(p-1)L_p + 1:pL_p,\; j} W_{QK,\text{time}}^{(r)} X_{(l-1)L_p + 1:lL_p,\; j}\right\}}.
$$

$$
H_{\text{time}, j}^{(r)} = A_{\text{time}}^{(r)}\!\left(X^{(j)}\right) X^{(j)} W_{V,\text{time}}^{(r)} \in \mathbb{R}^{P \times d_v}, \qquad H_{\text{time}, j} = \left[H_{\text{time}, j}^{(1)} \cdots H_{\text{time}, j}^{(m)}\right] \in \mathbb{R}^{P \times m d_v},
$$

$$
U^{(j)} = X^{(j)} + H_{\text{time}, j} W_{O,\text{time}} = X^{(j)} + \sum_{r=1}^{m} A_{\text{time}}^{(r)}\!\left(X^{(j)}\right) X^{(j)} W_{VO,\text{time}}^{(r)} \in \mathbb{R}^{P \times L_p}.
$$

Break down the form of $U^{(j)}$:

* its first row:

  $$
  X_{1:L_p,\; j}^\top + \sum_{r = 1}^m \sum_{q = 1}^P A_{\text{time}, 1q}^{(r)} X^\top_{(q-1)L_p + 1:qL_p,\; j} W_{VO,\text{time}}^{(r)},
  $$

* its second row:

  $$
  X_{L_p+1:2L_p,\; j}^\top + \sum_{r = 1}^m \sum_{q = 1}^P A_{\text{time}, 2q}^{(r)} X^\top_{(q-1)L_p + 1:qL_p,\; j} W_{VO,\text{time}}^{(r)},
  $$

* $\dots$

**Tensor Transposition Between Sub-layers:** Stacking $U^{(1)}, \dots, U^{(N)}$ along axis $0$ forms a tensor of shape $(N, P, L_p)$ (variates as batch axis). Transposing axes $(0, 1)$ gives shape $(P, N, L_p)$ (patches as batch axis), holding the exact same elements $u_{p,j} = U^{(j)}_{p,:} \in \mathbb{R}^{1 \times L_p}$ sliced row-wise by patch $p$ instead of column-wise by variate $j$.

### Step 2: Group Self-Attention (At Each Patch $p$, Across $N$ Variates)

For each patch index $p \in \{1, \dots, P\}$, assemble the cross-variate matrix $\tilde{U}^{(p)} \in \mathbb{R}^{N \times L_p}$ whose $j$-th row is $U^{(j)}_{p,:}$:

$$
\tilde{U}^{(p)} = \begin{bmatrix} U^{(1)}_{p, :} \\ \vdots \\ U^{(N)}_{p, :} \end{bmatrix} \in \mathbb{R}^{N \times L_p}.
$$

Weights are shared across all $P$ patches. For each patch $p \in \{1, \dots, P\}$ and head $r \in \{1, \dots, m\}$:

$$
A_{\text{grp}}^{(r)}\!\left(\tilde{U}^{(p)}\right) = \mathrm{softmax}\!\left(\frac{\tilde{U}^{(p)} W_{Q,\text{grp}}^{(r)} W_{K,\text{grp}}^{(r)\top} \tilde{U}^{(p)\top}}{\sqrt{d_k}}\right) \in \mathbb{R}^{N \times N}.
$$

Break down the form of $A_{\text{grp}}^{(r)}$: the $(i,v)$ entry is

$$
A_{\text{grp}, iv}^{(r)} = \dfrac{\exp\!\left\{\frac{1}{\sqrt{d_k}} U_{p, :}^{(i)} W_{QK,\text{grp}}^{(r)} \left(U_{p, :}^{(v)}\right)^\top\right\}}{\sum_{l = 1}^N \exp\!\left\{\frac{1}{\sqrt{d_k}} U_{p, :}^{(i)} W_{QK,\text{grp}}^{(r)} \left(U_{p, :}^{(l)}\right)^\top\right\}}.
$$

$$
H_{\text{grp}, p}^{(r)} = A_{\text{grp}}^{(r)}\!\left(\tilde{U}^{(p)}\right) \tilde{U}^{(p)} W_{V,\text{grp}}^{(r)} \in \mathbb{R}^{N \times d_v}, \qquad H_{\text{grp}, p} = \left[H_{\text{grp}, p}^{(1)} \cdots H_{\text{grp}, p}^{(m)}\right] \in \mathbb{R}^{N \times m d_v},
$$

$$
\tilde{Z}^{(p)} = \tilde{U}^{(p)} + H_{\text{grp}, p} W_{O,\text{grp}} = \tilde{U}^{(p)} + \sum_{r=1}^{m} A_{\text{grp}}^{(r)}\!\left(\tilde{U}^{(p)}\right) \tilde{U}^{(p)} W_{VO,\text{grp}}^{(r)} \in \mathbb{R}^{N \times L_p}.
$$

Break down the form of $\tilde{Z}^{(p)}$:

* its first row:

  $$
  U_{p, :}^{(1)} + \sum_{r = 1}^m \sum_{v = 1}^N A_{\text{grp}, 1v}^{(r)} U_{p, :}^{(v)} W_{VO,\text{grp}}^{(r)},
  $$

* its second row:

  $$
  U_{p, :}^{(2)} + \sum_{r = 1}^m \sum_{v = 1}^N A_{\text{grp}, 2v}^{(r)} U_{p, :}^{(v)} W_{VO,\text{grp}}^{(r)},
  $$

* $\dots$

Transposing axes $(0, 1)$ back reassembles $Z^{(j)} \in \mathbb{R}^{P \times L_p}$ for each variate $j = 1, \dots, N$.

### Step 3: Shared Per-Variate Linear Readout (No Future Masking)

Unpatch each variate $Z^{(j)} \in \mathbb{R}^{P \times L_p}$ back into chronological order via $z_j = \mathrm{vec}(Z^{(j)\top}) \in \mathbb{R}^T$ and project with a shared $W_S \in \mathbb{R}^{T \times S}$:

$$
\hat{y}_j = W_S^\top z_j \in \mathbb{R}^S, \qquad \hat{Y} = \begin{bmatrix} \hat{y}_1 & \cdots & \hat{y}_N \end{bmatrix} \in \mathbb{R}^{S \times N}
$$

### Structural Design Notes

* **Why $W_S$ must be shared across variates (never flattened `Dense(S*N)`):** A flattened $(TN \times SN)$ dense layer creates a direct linear shortcut between variates, allowing the head to solve the multivariate regression independently and completely bypass group attention. Sharing $W_S \in \mathbb{R}^{T \times S}$ across columns mirrors Chronos-2's channel-independent output head and ensures $100\%$ of cross-channel influence flows through $A_{\text{grp}}$.
* **Why dropping future masking ($P_f$) is preferable in 1 block:** Real Chronos-2 appends $P_f$ masked future slots mainly to handle arbitrary horizons $S$, missing gaps, and `KC` covariates in one unified grid. In a 1-block no-PE model, reading only future slots causes history-patch group attention to drop out completely and causes zero-initialized future queries to collapse. Reading out from the $P$ history patches avoids both degeneracies.
* **Why $L_p > 1$ matters:** The bilinear score matrix $W_{Q,\text{grp}}^{(r)} W_{K,\text{grp}}^{(r)\top} \in \mathbb{R}^{L_p \times L_p}$ allows group attention to score variates by empirical within-patch covariance (diagonal) and within-patch lagged cross-covariance up to lag $L_p - 1$ (off-diagonals). Setting $L_p = 1, P = T$ recovers a scalar-token axial model; setting $P = 1, L_p = T$ collapses the block into iTransformer.

---

## 4. How Increasing Covariate Count $N$ Distorts the Group-Attention Matrix $A_{\text{grp}}$

To connect the $N$-variate model ($X \in \mathbb{R}^{T \times N} \mapsto \hat{Y} \in \mathbb{R}^{S \times N}$) to the RQ2 regimes, fix variate $1$ without loss of generality as the focal variate being forecast (lookback history $x_1 = X_{:,1} \in \mathbb{R}^T$, $S$-step-ahead target $y_1 \in \mathbb{R}^S$, forecast $\hat{y}_1 = W_S^\top z_1$), and treat variates $2, \dots, N$ as $K = N - 1$ auxiliary covariates (lookback histories $x_2, \dots, x_N$). Even though the unpatched representation $z_1 \in \mathbb{R}^T$ and every learned parameter matrix ($W_Q, W_K, W_V, W_O, W_S$) have shapes completely **independent of $N$**, increasing the number of covariates $K$ ($N = 1 + K$) directly alters the **row-wise softmax normalization** inside $A_{\text{grp}}^{(r)}(\tilde{U}^{(p)}) \in \mathbb{R}^{N \times N}$.

Writing row $1$ (focal variate $1$, corresponding to history $x_1$ and forecast $\hat{y}_1$) of $\tilde{Z}^{(p)}$ explicitly:

$$
\tilde{Z}^{(p)}_{1,:} = U^{(1)}_{p,:} + \sum_{r=1}^{m} \left( A_{\text{grp}, 11}^{(r)}\, U^{(1)}_{p,:} + \sum_{k=2}^{N} A_{\text{grp}, 1k}^{(r)}\, U^{(k)}_{p,:} \right) W_{VO,\text{grp}}^{(r)}
$$

where, letting $s_{1k}^{(r)} = \frac{1}{\sqrt{d_k}} U^{(1)}_{p,:} W_{Q,\text{grp}}^{(r)} W_{K,\text{grp}}^{(r)\top} U^{(k)\top}_{p,:}$, each attention weight is governed by a fixed probability budget summing to $1$:

$$
A_{\text{grp}, 1k}^{(r)} = \frac{\exp\!\left(s_{1k}^{(r)}\right)}{\exp\!\left(s_{11}^{(r)}\right) + \sum_{\ell=2}^{N} \exp\!\left(s_{1\ell}^{(r)}\right)}, \qquad \sum_{k=1}^{N} A_{\text{grp}, 1k}^{(r)} = 1
$$

Because every added covariate enters the denominator with a strictly positive exponential $\exp(s_{1\ell}^{(r)}) > 0$, increasing $K$ breaks $A_{\text{grp}}^{(r)}$ across all three RQ2 regimes:

### 4.1. Duplicates (RQ2-c: $K$ Exact Copies of One Noisy Proxy $x_2$)

* Cases where $x_2 = x_3 = \dots = x_N$:
  * Every copy $\ell = 2, \dots, N$ has the identical representation $U^{(\ell)}_{p,:} = U^{(2)}_{p,:}$ and identical logit $s_{1\ell}^{(r)} = s_{12}^{(r)}$. Collapsing the $K$ identical terms yields:

    $$
    \sum_{k=2}^{N} A_{\text{grp}, 1k}^{(r)}\, U^{(k)}_{p,:} = \frac{\exp\!\left(s_{12}^{(r)} + \log K\right)}{\exp\!\left(s_{11}^{(r)}\right) + \exp\!\left(s_{12}^{(r)} + \log K\right)}\, U^{(2)}_{p,:}.
    $$

  * Turning the sum into $\sum_{k=1}^{N} A_{\text{grp}, 1k}^{(r)}\, U^{(k)}_{p,:} = w_{11} U_{p, :}^{(1)} + w_{12} U_{p, :}^{(2)}$, where:

    $$
    w_{11} = \dfrac{\exp\!\left\{s_{11}^{(r)}\right\}}{\exp\!\left\{s_{11}^{(r)}\right\} + \exp\!\left\{s_{12}^{(r)} + \log K\right\}}, \qquad w_{12} = 1 - w_{11}.
    $$

  * Furthermore, the prediction becomes:

    $$
    \tilde{Z}_{1,:}^{(p)} = U_{p,:}^{(1)} + \sum_{r = 1}^m \left(w_{11} U_{p, :}^{(1)} + w_{12} U_{p, :}^{(2)}\right) W_{VO,\text{grp}}^{(r)},
    $$

    $$
    \tilde{Z}_{2,:}^{(p)} = U_{p,:}^{(2)} + \sum_{r = 1}^m \left(w_{21} U_{p, :}^{(1)} + w_{22} U_{p, :}^{(2)}\right) W_{VO,\text{grp}}^{(r)},
    $$

    $$
    \tilde{Z}_{2,:}^{(p)} = \tilde{Z}_{3,:}^{(p)} = \dots = \tilde{Z}_{N,:}^{(p)}.
    $$

  * **Effect on $A_{\text{grp}}$:** Duplicating a channel adds **$+\log K$ to its effective logit** despite contributing zero new information.
  * As $K$ increases, variate $1$'s self-weight $w_{11} \to 0$ and the group-attention output saturates on $100\%$ of the single noisy proxy $U^{(2)}_{p,:}$, over-weighting its idiosyncratic noise $\eta_{2,t}$ relative to variate $1$'s own history $x_1$.

* Cases where things are duplicated in bundles with $B$ bundles denoting $C_1, \dots, C_B$. Without loss of generality, assume $U_{p,:}^{(1)}, \dots, U_{p,:}^{(B)}$ represent bundles $b = 1, \dots, B$, and let $|C_b|$ be the cardinality of bundle $b$. In this case:
  * $\sum_{v = 1}^N A_{\text{grp}, 1v}^{(r)} U_{p, :}^{(v)} = w_{11} U_{p, :}^{(1)} + w_{12} U_{p, :}^{(2)} + \dots + w_{1B} U_{p, :}^{(B)}$,
  * where:

    $$
    w_{11} = \dfrac{\exp\{s_{11}^{(r)} + \log |C_1|\}}{\sum_{b = 1}^B \exp\{s_{1b}^{(r)} + \log |C_b|\}}.
    $$

  * Not as severe as the above case, but still points out the importance of reducing the $N \times N$ attention matrix to $B \times B$ to avoid information distortion.

### 4.2. Distractors (RQ2-d: 1 True Proxy $x_2$ + $K-1$ Irrelevant AR(1) Series)

The weight on the single informative channel $k = 2$ becomes:

$$
A_{\text{grp}, 12}^{(r)} = \frac{\exp\!\left(s_{12}^{(r)}\right)}{\exp\!\left(s_{11}^{(r)}\right) + \exp\!\left(s_{12}^{(r)}\right) + \sum_{\ell=3}^{N} \exp\!\left(s_{1\ell}^{(r)}\right)}
$$

* **Denominator dilution ($O(1/K)$):** With fixed parameters and finite-norm patches, the distractor sum scales as $\sum_{\ell=3}^{N} \exp(s_{1\ell}^{(r)}) = \Theta(K)$. Both variate $1$'s self-weight $A_{\text{grp}, 11}^{(r)}$ and the true proxy weight $A_{\text{grp}, 12}^{(r)}$ shrink as $O(1/K)$, while the irrelevant distractors absorb $1 - O(1/K) \to 1$ of the attention budget.
* **Persistence amplification (Jensen's inequality & spurious correlation):** When distractors are persistent AR(1) processes ($\rho = 0.95$), spurious finite-sample correlation within a patch makes the score variance $\mathrm{Var}(s_{1\ell}^{(r)})$ large, inflating $\mathbb{E}[\exp(s_{1\ell}^{(r)})]$ and accelerating dilution.
* **Biased noise selection & Score-route leakage:** Softmax selectively up-weights whichever distractors happen to align positively with $U^{(1)}_{p,:}$ on patch $p$ (so the distractor sum is not zero-mean). Moreover, via the **Score Jacobian ($D_{\text{grp}}$)**, perturbing an irrelevant distractor $X^{(j)}$ shifts the softmax denominator and alters $A_{\text{grp}, 11}^{(r)}$, distorting variate $1$'s own self-representation $U^{(1)}_{p,:}$ even if $A_{\text{grp}, 1j}^{(r)}$ is small.

### 4.3. Marginally Independent Variates ($x_1 \perp x_2 \perp \dots \perp x_N$)

Because time self-attention acts strictly within each variate with no cross-channel mixing, $x_1 \perp x_2 \perp \dots \perp x_N$ implies that at any fixed patch $p$, the post-time-attention rows $U^{(1)}_{p,:}, \dots, U^{(N)}_{p,:} \in \mathbb{R}^{1 \times L_p}$ are mutually independent. Assume zero-mean variates ($\mathbb{E}[U^{(v)}_{p,:}] = 0$) with covariances $\Sigma_v = \mathbb{E}\!\left[(U^{(v)}_{p,:})^\top U^{(v)}_{p,:}\right]$.

* **Diagonal vs. off-diagonal logits:** For $s_{iv}^{(r)} = \frac{1}{\sqrt{d_k}}\, U^{(i)}_{p,:} W_{QK,\text{grp}}^{(r)} \left(U^{(v)}_{p,:}\right)^\top$, conditioning on $U^{(i)}_{p,:}$ separates the diagonal from the $N - 1$ off-diagonal terms:
  * _Diagonal ($v = i$):_ $s_{ii}^{(r)}$ is a quadratic form in $U^{(i)}_{p,:}$ with nonzero mean $\mathbb{E}[s_{ii}^{(r)}] = \frac{1}{\sqrt{d_k}}\mathrm{tr}(W_{QK,\text{grp}}^{(r)}\Sigma_i)$ and $O_p(1)$ magnitude independent of $N$.
  * _Off-diagonal ($v \neq i$):_ Since $U^{(v)}_{p,:} \perp U^{(i)}_{p,:}$, each off-diagonal logit is centered at $0$ with strictly positive conditional variance:

    $$
    \mathbb{E}\!\left[s_{iv}^{(r)} \,\middle\vert{}\, U^{(i)}_{p,:}\right] = 0, \qquad \mathrm{Var}\!\left(s_{iv}^{(r)} \,\middle\vert{}\, U^{(i)}_{p,:}\right) = \frac{1}{d_k}\, U^{(i)}_{p,:} W_{QK,\text{grp}}^{(r)} \Sigma_v W_{QK,\text{grp}}^{(r)\top} \left(U^{(i)}_{p,:}\right)^\top > 0.
    $$

* **Form and $N$-scaling of $A_{\text{grp}}^{(r)}$:** Separating the diagonal from the off-diagonal terms gives:

  $$
  A_{\text{grp}, ii}^{(r)} = \frac{\exp\!\left(s_{ii}^{(r)}\right)}{\exp\!\left(s_{ii}^{(r)}\right) + \sum_{\ell \neq i} \exp\!\left(s_{i\ell}^{(r)}\right)}, \qquad A_{\text{grp}, iv}^{(r)} = \frac{\exp\!\left(s_{iv}^{(r)}\right)}{\exp\!\left(s_{ii}^{(r)}\right) + \sum_{\ell \neq i} \exp\!\left(s_{i\ell}^{(r)}\right)} \quad (v \neq i).
  $$

  For any fixed, finite $W_{QK,\text{grp}}^{(r)} \neq 0$, $A_{\text{grp}}^{(r)}$ remains a dense, strictly positive random row-stochastic matrix rather than collapsing to $I_N$:
  * By Jensen's inequality, $\mathbb{E}\!\left[\exp(s_{i\ell}^{(r)}) \,\middle\vert{}\, U^{(i)}_{p,:}\right] \ge \exp\!\left(\mathbb{E}[s_{i\ell}^{(r)} \mid U^{(i)}_{p,:}]\right) = 1$ (strictly $> 1$ whenever $\mathrm{Var}(s_{i\ell}^{(r)} \mid U^{(i)}_{p,:}) > 0$; for Gaussian $U^{(\ell)}_{p,:}$, this equals $\exp\!\left(\frac{1}{2}\mathrm{Var}(s_{i\ell}^{(r)} \mid U^{(i)}_{p,:})\right)$).
  * Conditional on $U^{(i)}_{p,:}$, the $N - 1$ off-diagonal terms $\{\exp(s_{i\ell}^{(r)})\}_{\ell \neq i}$ are mutually independent. For i.i.d. variates with finite conditional MGF (and similarly for non-identical variates under bounded second moment), the Weak Law of Large Numbers yields:

    $$
    \frac{1}{N - 1} \sum_{\ell \neq i} \exp\!\left(s_{i\ell}^{(r)}\right) \xrightarrow{\;p\;} \mathbb{E}\!\left[\exp\!\left(s_{i\ell}^{(r)}\right) \,\middle\vert{}\, U^{(i)}_{p,:}\right] \in [1, \infty) \quad \Longrightarrow \quad \sum_{\ell \neq i} \exp\!\left(s_{i\ell}^{(r)}\right) = \Theta_p(N).
    $$

  * Consequently, multiplying $A_{\text{grp}, ii}^{(r)}$ by $N$ converges in probability to $\exp(s_{ii}^{(r)}) / \mathbb{E}[\exp(s_{i\ell}^{(r)}) \mid U^{(i)}_{p,:}] \in (0, \infty)$, giving:

    $$
    A_{\text{grp}, ii}^{(r)} = \Theta_p\!\left(\frac{1}{N}\right), \qquad \sum_{v \neq i} A_{\text{grp}, iv}^{(r)} = 1 - \Theta_p\!\left(\frac{1}{N}\right) \xrightarrow{\;p\;} 1.
    $$

* **Effect on $\tilde{Z}^{(p)}_{1,:}$:** Writing row $1$ as $\tilde{Z}^{(p)}_{1,:} = U^{(1)}_{p,:} + \sum_{r=1}^m \left(A_{\text{grp}, 11}^{(r)} U^{(1)}_{p,:} + \sum_{k=2}^N A_{\text{grp}, 1k}^{(r)} U^{(k)}_{p,:}\right) W_{VO,\text{grp}}^{(r)}$ reveals three distortions:
  * _Loss of $N = 1$ calibration:_ At $N = 1$, $A_{\text{grp}, 11}^{(r)} = 1$; as independent variates are added, $A_{\text{grp}, 11}^{(r)} = \Theta_p(1/N) \to 0$, wiping out variate $1$'s own update $U^{(1)}_{p,:} W_{VO,\text{grp}}^{(r)}$.
  * _Finite-$N$ noise injection:_ Nearly the entire attention budget is absorbed by irrelevant variates, with softmax selectively up-weighting whichever $U^{(k)}_{p,:}$ randomly score highest on patch $p$.
  * _Nonzero asymptotic bias:_ Unlike uniform pooling ($\frac{1}{N}\sum_{k=2}^N U^{(k)}_{p,:} \xrightarrow{p} 0$), softmax does not average out to $0$ as $N \to \infty$:

    $$
    \sum_{k=2}^N A_{\text{grp}, 1k}^{(r)}\, U^{(k)}_{p,:} \xrightarrow{\;p\;} \frac{\mathbb{E}\!\left[\exp\!\left(s_{1k}^{(r)}\right) U^{(k)}_{p,:} \,\middle\vert{}\, U^{(1)}_{p,:}\right]}{\mathbb{E}\!\left[\exp\!\left(s_{1k}^{(r)}\right) \,\middle\vert{}\, U^{(1)}_{p,:}\right]} \;\neq\; 0
    $$

    (simplifying to $\frac{1}{\sqrt{d_k}}\, U^{(1)}_{p,:} W_{QK,\text{grp}}^{(r)} \Sigma$ for i.i.d. Gaussian variates with covariance $\Sigma$), replacing the intended self-update with a distorted map depending on the irrelevant covariates' covariance.

### Contrast With Uniform Pooling ($A_{\text{grp}} = \frac{1}{N}\mathbf{1}\mathbf{1}^\top$)

Replacing softmax with constant uniform pooling reduces group attention to:

$$
\tilde{Z}^{(p)} = \tilde{U}^{(p)} + \frac{1}{N}\mathbf{1}\mathbf{1}^\top \tilde{U}^{(p)} \left(\sum_{r=1}^{m} W_{VO,\text{grp}}^{(r)}\right)
$$

* **What uniform pooling fixes:** Eliminates the Score Jacobian ($D_{\text{grp}} = 0$) and completely removes in-patch noise chasing in RQ2-b, restoring clean $O(1/K)$ denoising.
* **What uniform pooling still fails on:** Because its denominator is literally $N = 1 + K$, it still suffers $K/(K+1)$ over-weighting on duplicates (RQ2-c) and $O(1/K)$ signal dilution on distractors (RQ2-d).

Neither learned softmax nor uniform pooling is immune to $N$ entering the denominator of $A_{\text{grp}}$—they fail through distinct Value-route vs. Score-route mechanisms, which makes decomposing $A_{\text{grp}}$ and $D_{\text{grp}}$ across these exact regimes a clean basis for both theoretical and empirical investigation.

---

## 5. Structure-Aware Subgroup Bundling ($N \to B$) and Dispersion-Resistant Normalization Across RQ2-b, RQ2-c, and RQ2-d

### 5.1 Setup: Focal-Variate Token + Similarity-Based Covariate Super-Tokens

Keep focal variate $1$ (history $x_1$, forecasting $\hat{y}_1$) as its own unbundled token $b = 1$ ($U^{(1)}_{p,:}$) and partition the $K = N - 1$ covariates ($x_2, \dots, x_N$) into $B - 1$ similarity-based clusters $C_2, \dots, C_B$, represented by their intra-bundle averages:

$$
\bar{U}^{(b)}_{p,:} = \frac{1}{|C_b|} \sum_{k \in C_b} U^{(k)}_{p,:} \in \mathbb{R}^{1 \times L_p}, \qquad b = 2, \dots, B
$$

Group attention then operates on the compressed $B \times B$ set $\{U^{(1)}_{p,:}, \bar{U}^{(2)}_{p,:}, \dots, \bar{U}^{(B)}_{p,:}\}$, paired with a dispersion-resistant normalizer (such as sparsemax / $\alpha$-entmax, $\log B$-scaled SSMax, or thresholded sigmoid). Below is how bundling and normalization behave—separately and jointly—on each RQ2 regime.

### 5.2 Marginally Independent Variates ($x_1 \perp x_2 \perp \dots \perp x_N$)

* **Ideal group-attention matrix:** When all $N$ variates are mutually independent, the Bayes-optimal group-attention matrix is exact channel independence, $A_{\text{grp}}^{(r)} = I_N$, which preserves $N = 1$ calibration with zero cross-channel leakage and zero Score Jacobian ($D_{\text{grp}} = 0$).
* **Why unconstrained softmax cannot realistically reach $I_N$:** Writing $W_{QK,\text{grp}}^{(r)} = \alpha G$ for a fixed matrix $G \in \mathbb{R}^{L_p \times L_p}$ and scalar magnitude $\alpha > 0$, each softmax entry takes the form:

  $$
  A_{\text{grp}, iv}^{(r)} = \frac{\exp\!\left(\frac{\alpha}{\sqrt{d_k}}\, U^{(i)}_{p,:} G \left(U^{(v)}_{p,:}\right)^\top\right)}{\sum_{\ell = 1}^N \exp\!\left(\frac{\alpha}{\sqrt{d_k}}\, U^{(i)}_{p,:} G \left(U^{(\ell)}_{p,:}\right)^\top\right)} \xrightarrow{\;\alpha \to +\infty\;} \mathbb{1}\!\left[v = \arg\max_{\ell \in \{1, \dots, N\}} U^{(i)}_{p,:} G \left(U^{(\ell)}_{p,:}\right)^\top\right]
  $$

  (whenever the maximizer is unique). Hence $A_{\text{grp}}^{(r)} \to I_N$ as $\alpha \to +\infty$ if and only if the self-score strictly dominates every off-diagonal score for every row $i$:

  $$
  U^{(i)}_{p,:} G \left(U^{(i)}_{p,:}\right)^\top \;>\; \max_{v \neq i}\, U^{(i)}_{p,:} G \left(U^{(v)}_{p,:}\right)^\top.
  $$

  * _How the $\alpha \to +\infty$ limit achieves $I_N$:_ If $G = c I_{L_p}$ ($c > 0$) and every variate patch is normalized to a common $\ell_2$-norm $\Vert{}U^{(v)}_{p,:}\Vert{}_2 = r > 0$ (e.g., via RMSNorm/LayerNorm), Cauchy–Schwarz guarantees:

    $$
    U^{(i)}_{p,:} G \left(U^{(v)}_{p,:}\right)^\top = c\, U^{(i)}_{p,:}\left(U^{(v)}_{p,:}\right)^\top \;\le\; c\,\Vert{}U^{(i)}_{p,:}\Vert{}_2 \Vert{}U^{(v)}_{p,:}\Vert{}_2 = c r^2 = U^{(i)}_{p,:} G \left(U^{(i)}_{p,:}\right)^\top,
    $$

    with strict inequality almost surely for continuous independent variates ($U^{(v)}_{p,:} \neq U^{(i)}_{p,:}$). Letting $\alpha \to +\infty$ then amplifies this positive margin infinitely, collapsing $A_{\text{grp}, ii}^{(r)} \to 1$ and $A_{\text{grp}, iv}^{(r)} \to 0$ for all $v \neq i$.
  * _Why this cannot realistically happen:_ First, driving $\Vert{}W_{QK,\text{grp}}^{(r)}\Vert{} \to \infty$ is unattainable under finite-step optimization or weight decay (and stalls learning via vanishing softmax gradients). Second, in our stripped-down 1-block model without LayerNorm, row norms $\Vert{}U^{(v)}_{p,:}\Vert{}_2$ vary randomly across variates; whenever an independent variate has a larger norm aligned with $U^{(i)}_{p,:}$ such that $U^{(i)}_{p,:} G (U^{(v)}_{p,:})^\top > U^{(i)}_{p,:} G (U^{(i)}_{p,:})^\top$, the $\alpha \to +\infty$ limit snaps weight $1$ onto the irrelevant variate $v \neq i$ instead of $i$.

* **Fix via freezing / masking:** Because independent variates remain singletons under bundling ($B = N$, $M = I_N$, $D_C = I_N$), bundle compression alone leaves $N \times N$ softmax unchanged. Achieving $I_N$ therefore requires **freezing $A_{\text{grp}}^{(r)} = I_N$** (equivalently applying an additive mask $\Omega_{iv} = -\infty$ for all $i \neq v$) and training all remaining parameters.

### 5.3 RQ2-c: Duplicates (Bundle Compression via $M$ and $D_C$)

Let $C_1, \dots, C_B$ partition $\{1, \dots, N\}$ into $B$ disjoint exact-duplicate bundles with cardinalities $|C_1|, \dots, |C_B|$ (the single duplicated proxy $x_2 = \dots = x_N$ is the special case $B = 2$ with $C_1 = \{1\}$, $C_2 = \{2, \dots, N\}$, and $|C_2| = K$), so that every variate $k \in C_b$ shares the identical patch representation $U^{(k)}_{p,:} = u^{(b)}_{p,:}$.

* **Why a row-equality constraint on $A_{\text{grp}}^{(r)}$ does not fix the bias:** Because $U^{(k)}_{p,:} = u^{(b)}_{p,:}$ for all $k \in C_b$, rows of unconstrained $A_{\text{grp}}^{(r)}$ belonging to the same bundle are *already* identical. The $+\log |C_b|$ logit inflation from Section 4.1 is a **column-multiplicity** distortion caused by bundle $b$ appearing $|C_b|$ times inside the softmax denominator of every row.
* **Bundling operators ($M$, $D_C$, and $\bar{U}^{(p)}$):**
  * **Cluster membership matrix $M \in \{0, 1\}^{N \times B}$:** Indicator matrix with entries $M_{ib} = \mathbb{1}[i \in C_b]$. Each row is one-hot ($M\mathbf{1}_B = \mathbf{1}_N$), and columns are mutually orthogonal indicator vectors.
  * **Bundle cardinality matrix $D_C \in \mathbb{R}^{B \times B}$:** Diagonal matrix of bundle sizes given by:

    $$
    D_C = M^\top M = \mathrm{diag}\!\left(|C_1|, \dots, |C_B|\right).
    $$

  * **Compressed bundle representation $\bar{U}^{(p)} \in \mathbb{R}^{B \times L_p}$:** Obtained by averaging rows within each bundle via $D_C^{-1} M^\top \in \mathbb{R}^{B \times N}$:

    $$
    \bar{U}^{(p)} = D_C^{-1} M^\top \tilde{U}^{(p)}, \qquad \bar{U}^{(b)}_{p,:} = \frac{1}{|C_b|} \sum_{k \in C_b} U^{(k)}_{p,:}.
    $$

    Under exact duplicates, $\bar{U}^{(b)}_{p,:} = u^{(b)}_{p,:}$ and $\tilde{U}^{(p)} = M \bar{U}^{(p)}$, so each bundle collapses to a single row independent of $|C_b|$. Averaging via $D_C^{-1} M^\top$ matches dropping redundant rows in the forward pass on exact copies while preserving permutation symmetry across duplicates and unifying directly with $O(1/K)$ denoising in RQ2-b.

* **Compressed $B \times B$ attention and simultaneous elimination of $+\log |C_b|$:** Define the $B \times B$ score and attention matrices on $\bar{U}^{(p)}$ as:

  $$
  \bar{S}^{(r)} = \frac{1}{\sqrt{d_k}} \bar{U}^{(p)} W_{QK,\text{grp}}^{(r)} \bar{U}^{(p)\top} \in \mathbb{R}^{B \times B}, \qquad \bar{A}^{(r)}\!\left(\bar{U}^{(p)}\right) = \mathrm{softmax}\!\left(\bar{S}^{(r)}\right) \in \mathbb{R}^{B \times B}.
  $$

  In unconstrained $N \times N$ attention, the score matrix $S^{(r)} = M \bar{S}^{(r)} M^\top$ repeats column $b$ exactly $|C_b|$ times, yielding biased bundle weights $w_{1b} \propto \exp(\bar{s}_{1b}^{(r)} + \log |C_b|)$. Applying softmax directly to $\bar{S}^{(r)} \in \mathbb{R}^{B \times B}$ ensures every bundle enters the denominator exactly once:

  $$
  \bar{w}_{1b} = \bar{A}^{(r)}_{1b} = \frac{\exp\!\left(\bar{s}_{1b}^{(r)}\right)}{\sum_{c=1}^{B} \exp\!\left(\bar{s}_{1c}^{(r)}\right)},
  $$

  removing every $+\log |C_b|$ bias simultaneously and restoring exact invariance to all cardinalities $|C_1|, \dots, |C_B|$ (for $B = 2$, the $2 \times 2$ attention input $\{U^{(1)}_{p,:}, U^{(2)}_{p,:}\}$ is algebraically identical to $K = 1$).

* **Broadcasting back and the equivalent $N \times N$ constrained operator:** To preserve the $(P, N, L_p)$ tensor shape for the residual connection and downstream blocks, broadcast the $B \times L_p$ attention output back to all $N$ variates by left-multiplying with $M$:

  $$
  \tilde{Z}^{(p)} = \tilde{U}^{(p)} + \sum_{r=1}^{m} M\,\bar{A}^{(r)}\!\left(\bar{U}^{(p)}\right)\bar{U}^{(p)} W_{VO,\text{grp}}^{(r)} = \tilde{U}^{(p)} + \sum_{r=1}^{m} \underbrace{\left(M\,\bar{A}^{(r)}\!\left(\bar{U}^{(p)}\right) D_C^{-1} M^\top\right)}_{A_{\text{grp}}^{\text{eq},(r)} \in \mathbb{R}^{N \times N}} \tilde{U}^{(p)} W_{VO,\text{grp}}^{(r)}.
  $$

  The equivalent $N \times N$ operator $A_{\text{grp}}^{\text{eq},(r)} = M \bar{A}^{(r)} D_C^{-1} M^\top$ is row-stochastic ($A_{\text{grp}}^{\text{eq},(r)}\mathbf{1}_N = M\bar{A}^{(r)} D_C^{-1} M^\top \mathbf{1}_N = M\bar{A}^{(r)}\mathbf{1}_B = \mathbf{1}_N$) with block-constant entries $\left(A_{\text{grp}}^{\text{eq},(r)}\right)_{iv} = \frac{1}{|C_b|}\bar{A}^{(r)}_{ab}$ for $i \in C_a, v \in C_b$: it enforces both identical rows within each bundle and uniform $1/|C_b|$ column splitting of the debiased bundle weight $\bar{A}^{(r)}_{ab}$.

* **Relation to $N \times N$ column logit debiasing:** On exact duplicates, $A_{\text{grp}}^{\text{eq},(r)}$ is algebraically identical to imposing a column-wise logit correction $-\log |C_{b(v)}|$ inside $N \times N$ softmax:

  $$
  A_{\text{grp}, iv}^{\text{bias},(r)} = \frac{\exp\!\left(s_{iv}^{(r)} - \log |C_{b(v)}|\right)}{\sum_{\ell=1}^{N} \exp\!\left(s_{i\ell}^{(r)} - \log |C_{b(\ell)}|\right)}.
  $$

  Physical $B \times B$ compression via $\bar{U}^{(p)} = D_C^{-1} M^\top \tilde{U}^{(p)}$ is strictly preferable as the general mechanism: it reduces attention complexity from $O(N^2)$ to $O(B^2)$ and—when bundles contain noisy proxies rather than exact copies (RQ2-b)—applies the orthogonal projection $P_M = M D_C^{-1} M^\top$ *before* computing scores, eliminating both cardinality bias and intra-bundle noise chasing ($D_{\text{grp}}^{\text{intra}} = 0$).

### 5.4 RQ2-d: Distractors (1 True Proxy $x_2$ + $K - 1$ Irrelevant Persistent AR(1) Series)

Here $K - 1$ mutually independent persistent ($\rho = 0.95$) distractors dilute $A_{\text{grp}, 11}^{(r)}$ and $A_{\text{grp}, 12}^{(r)}$ at rate $O(1/K)$ under standard softmax and inject biased noise plus Score-route leakage.

* **Structure-Aware Bundling Alone ($N \to B$ + Softmax) — Fails to compress $N$:**
  * Because independent distractors have zero expected pairwise correlation with each other and with $x_2$, similarity clustering cannot merge them without corrupting signal—leaving them as roughly $K - 1$ singleton bundles ($B \approx N$).
  * Running fixed-temperature softmax over $B \times B$ therefore brings back the exact same $O(1/K)$ denominator dilution.
  * *(Lookback-horizon filtering caveat:)* If clustering acts as a hard block-diagonal filter—keeping only the cluster containing focal variate $1$ and discarding all other clusters—it can reject distractors, **provided** similarity is estimated across the **full lookback $T$** rather than a single $L_p = 16$-step patch where persistent $\rho = 0.95$ distractors produce large spurious finite-sample correlations.
* **Dispersion-Resistant Normalizers — Solve denominator dilution:**
  * **Sparsemax / $\alpha$-entmax:** Any singleton distractor bundle with score $s_{1b} < \tau$ receives **exact zero weight ($A_{\text{grp}, 1b}^{(r)} = 0$)**. By the Jacobian formula in Section 6.2, an inactive distractor contributes **exact zero Value Jacobian and exact zero Score Jacobian ($D_{\text{grp}, 1b} = 0$)**—perturbing it does not shift $\tau$, $A_{\text{grp}, 11}^{(r)}$, or $A_{\text{grp}, 12}^{(r)}$.
  * **SSMax ($\gamma \log B$):** Amplifies the signal-to-distractor weight ratio by $B^{\gamma(s_{12} - s_{1\ell})}$, suppressing the $O(K)$ distractor sum whenever $\gamma(s_{12} - \max_{\ell \ge 3} s_{1\ell}) > 1$. Its remaining vulnerability is extreme-value sensitivity if a persistent distractor spuriously outscores $x_2$ on a short patch.
  * **Gated / Thresholded Sigmoid:** Eliminates the shared denominator entirely so adding $K - 1$ low-scoring distractors never shrinks $A_{\text{grp}, 11}^{(r)}$ or $A_{\text{grp}, 12}^{(r)}$ (requiring a sparsity threshold or $-\log K$ bias to avoid accumulating $O(\sqrt{K})$ positive tail noise).

### 5.5 Regime-by-Regime Comparison Matrix and Complementarity Summary

| Mechanism | RQ2-b: Independent Proxies | RQ2-c: Duplicates | RQ2-d: Distractors |
| :--- | :--- | :--- | :--- |
| **Standard Softmax ($N \times N$)** | Fails ($K = 4 \to 16$): $A_{11} \to 0$ and in-patch noise chasing | Fails: $+\log K$ logit inflation, saturates on noisy copy | Fails: $O(1/K)$ denominator dilution + Score leakage |
| **Uniform Pooling ($A = \frac{1}{N}\mathbf{1}\mathbf{1}^\top$)** | **Optimal** denoising ($D_{\text{grp}} = 0$, $O(1/K)$ variance) | Fails: over-weights copy by $K/(K+1)$ | Fails: $O(1/K)$ signal dilution |
| **Bundling Alone ($N \to B$ + Softmax)** | **Solves:** collapses to $B = 2$, clean $O(1/K)$ intra-bundle average | **Solves:** collapses copies to $B = 2$, strictly invariant to $K$ | Fails: distractors stay singletons ($B \approx N$) |
| **Dispersion-Resistant Norm Alone ($N \times N$)** | **Hurts:** sharpening amplifies noise chasing / drops proxies | Fails: weights still drift or collapse with $K$ (e.g., sparsemax) | **Solves dilution:** zeroes out or suppresses low-score distractors |
| **Bundling ($N \to B$) + Sparse / Dispersion-Resistant Norm** | **Solves:** $K$ proxies average into 1 bundle ($B = 2$); both bundles remain active | **Solves:** $K$ copies collapse to 1 bundle ($B = 2$); strictly invariant to $K$ | **Solves:** true proxy survives; singleton distractor bundles get exact $0$ weight & $D_{\text{grp}} = 0$ |

**Core Complementarity:** **Structure-aware subgroup bundling** resolves *correlated redundancy* before attention ever runs—performing optimal $D_{\text{grp}} = 0$ averaging in RQ2-b and exact deduplication in RQ2-c—while **dispersion-resistant normalization** resolves *uncorrelated cardinality* in RQ2-d by assigning exact zero weight (and zero Value/Score Jacobian) to the remaining singleton distractor bundles without shrinking $A_{\text{grp}, 11}^{(r)}$ or $A_{\text{grp}, 12}^{(r)}$.

---

# 6. Experiments

## 6.1 Question: In the duplicate and independent cases, can the bundled and identity attention matrix beat the standard one?

### Experiment Grid

| Factor | Values |
| :--- | :--- |
| **Data regime (`case`)** | `independent` (parameter $N$); `duplicates` (parameters $B$, `len_CB`) |
| **AR type (`dataset_type`)** | `R2` |
| **Covariate structure** | Independent: $N = 50$; Duplicates: $B = 10$, `len_CB` $= 5$ |
| **Window / patching** | Lookback $T = 20$, patch length $L_p = 5$ ($P = T / L_p$), horizon $S = 3$ |
| **Data seed** | `12345`, `56789`, `12`, `42` |
| **Init seed** | `0`, `1`, `2` (all models) |
| **Series length** $n$ | `1,000`; `5,000`; `10,000`; `50,000` |
| **Model** | `Chronos_2_standard`, `Chronos_2_identity`, `Chronos_2_bundled` |
| **Model configs** | `1` blocks; `1` / `3` attention heads |

### Data (`Data_Generator_chronos`)

* **Process:** Stationary $\mathrm{AR}(p)$ with burn-in `2,000`, $\sigma = 1$, and AR order fixed at $p = 5$ for every lookback.
* **Regimes:**
  * **`independent`:** $N$ mutually independent $\mathrm{AR}(5)$ series ($M = I_N$).
  * **`duplicates`:** $B$ independent base $\mathrm{AR}(5)$ bundle series, each replicated `len_CB` times ($N = \sum_{b=1}^{B} \vert{}C_b\vert{}$), with membership matrix $M \in \{0, 1\}^{N \times B}$.
* **Split:** Chronological split—80% train, 20% test (separated by embargo $T + S + 1$); the last 10% of train is used as validation.
* **Input / Target shapes:** $X \in \mathbb{R}^{T \times N}$, $Y \in \mathbb{R}^{S \times N}$ (`float32`). Non-overlapping patching ($T \to P \times L_p$) is performed inside `Chronos_2_rep.call()`.

### Architecture (`Chronos_2_rep`)

* **Backbone:** `n_blocks` $\in \{1, 3\}$ stacked blocks of `[TimeAttention_Layer -> GrpAttention_Layer]` with `h` $\in \{1, 3\}$ heads per layer, no embeddings, no positional encoding, no FFN, and no future masking.
* **Readout:** Shared per-variate linear head $W_S \in \mathbb{R}^{T \times S}$ applied independently to each variate so 100% of cross-channel interaction flows through `GrpAttention_Layer`.
* **Group-attention variants:**
  * `Chronos_2_standard`: $N \times N$ softmax attention (`independent` and `duplicates`).
  * `Chronos_2_identity`: $A_{\text{grp}} = I_N$ (`independent` baseline).
  * `Chronos_2_bundled`: $B \times B$ compressed attention using $M$ (`duplicates` baseline).

### Training

| Setting | Value |
| :--- | :--- |
| **Loss** | MSE |
| **Dropout** | `0` |
| **LayerNorm** | `off` (`use_norm=False`) |
| $d_k = d_v$ | `64` |
| **Optimizer** | Adam, learning rate $5 \times 10^{-3}$ |
| **Batch size** | $\min(1024, \max(32, n/25))$ (small $n$ still gets about 20 steps per epoch) |
| **Learning-rate decay** | `ReduceLROnPlateau`, factor `0.5`, patience `5`, min $10^{-5}$ |
| **Early stopping** | patience `15`, restore best weights |
| **Max epochs** | `500` |
| **Speed** | `steps_per_execution=32`, `jit_compile=True` |

Learning-rate decay matters at large $n$: without it, Adam's noise floor can make the coefficient error level off and mimic structural error.

### Results

![[Pasted image 20261204120132.png]]

* The fixes help in reducing the training time and resources and sometimes in MSE;
* There is no theoretical guarantee about uniform convergence of the loss from applying these fixes.

---

## 6.2 Question: Under a shared-latent-factor dependence structure, when is uniform cross-channel pooling (`Chronos_2_pooling`) safe—and able to beat standard learned softmax attention (`Chronos_2_standard`)—as covariate count $N$ grows across symmetric same-sign versus opposite-sign loading regimes?

### Experiment Grid

| Factor | Values |
| :--- | :--- |
| **Data regime (`case`)** | `dependent` (parameters $N$, `lam`, `lambda_mode`, `neg_frac`) |
| **AR type (`dataset_type`)** | `R2` (shared latent process $z_t$) |
| **Loading regime (`lambda_mode`)** | `same` (all $+\lambda$); `balanced` ($50\%\, +\lambda / 50\%\, -\lambda$); `imbalanced` ($80\%\, +\lambda / 20\%\, -\lambda$, `neg_frac` $= 0.2$) |
| **Loading magnitude (`lam`)** | $\lambda = 0.75$ |
| **Covariate count ($N$)** | $N \in \{10, 20, 50\}$ (even and divisible by $5$ for exact `balanced` and `imbalanced` splits) |
| **Window / patching** | Lookback $T = 20$, patch length $L_p = 5$ ($P = T / L_p = 4$), horizon $S = 3$ |
| **Data seed** | `12345`, `56789`, `12`, `42` |
| **Init seed** | `0`, `1`, `2` (all models) |
| **Series length** $n$ | `1,000`; `5,000`; `10,000`; `50,000` |
| **Model** | `Chronos_2_standard`, `Chronos_2_pooling` |
| **Model configs** | `1` block; `1` / `3` attention heads |

### Data (`Data_Generator_chronos`)

* **Latent process:** Single stationary $\mathrm{AR}(p)$ factor $z_t$ (`R2`) with burn-in `2,000`, innovation $\sigma = 1$, and AR order fixed at $p = 5$ (no variance rescaling of $z_t$).
* **Observed variates:** $X_{t,j} = \lambda_j z_t + \sqrt{1 - \lambda_j^2}\,\eta_{j,t}$ for $j = 1, \dots, N$, where $\eta_{j,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \mathrm{Var}(z_t))$ across both $t$ and $j$ and independent of $z_t$ (so $\mathrm{Var}(X_{t,j}) = \mathrm{Var}(z_t)$ and $\lambda_j^2$ is the exact signal-to-total-variance ratio).
* **Loading regimes (`lambda_mode`, $\vert{}\lambda_j\vert{} = \lambda = 0.75$):**
  * **`same`:** $\lambda_j = +\lambda$ for all $j$ ($M \in \{0, 1\}^{N \times 1}$, single sign group). Tests pure $O(1/N)$ cross-channel denoising versus softmax routing variance.
  * **`balanced`:** $N/2$ channels with $+\lambda$ and $N/2$ with $-\lambda$ ($\bar{\lambda} = 0$; $M \in \{0, 1\}^{N \times 2}$). Tests signal cancellation inside uniform pooling.
  * **`imbalanced`:** $(1 - \text{neg\_frac}) N$ channels with $+\lambda$ and $\text{neg\_frac}\cdot N$ with $-\lambda$ ($\bar{\lambda} > 0$; $M \in \{0, 1\}^{N \times 2}$). Tests sign-mismatch broadcasting bias on the minority channels.
* **Split:** Chronological split—80% train, 20% test (separated by embargo $T + S + 1$); the last 10% of train is used as validation.
* **Input / Target shapes:** $X \in \mathbb{R}^{T \times N}$, $Y \in \mathbb{R}^{S \times N}$ (`float32`). Non-overlapping patching ($T \to P \times L_p$) is performed inside `Chronos_2_rep.call()`.

### Architecture (`Chronos_2_rep`)

* **Backbone:** `n_blocks = 1` block of `[TimeAttention_Layer -> GrpAttention_Layer]` with `h` $\in \{1, 3\}$ heads per layer, no embeddings, no positional encoding, no FFN, and no future masking.
* **Readout:** Shared per-variate linear head $W_S \in \mathbb{R}^{T \times S}$ applied independently to each variate so 100% of cross-channel interaction flows through `GrpAttention_Layer`.
* **Group-attention variants:**
  * `Chronos_2_standard`: $N \times N$ learned softmax group attention (`grp_mode='standard'`).
  * `Chronos_2_pooling`: $A_{\text{grp}} = \frac{1}{N}\mathbf{1}_N \mathbf{1}_N^\top$ uniform cross-variate mean pooling (`grp_mode='pooling'`, zero Score Jacobian $D_{\text{grp}} = 0$).
  * `Chronos_2_identity`: $A_{\text{grp}} = I_N$ channel-independent floor (`grp_mode='identity'`).
  * `Chronos_2_bundled`: $B \times B$ sign-group compressed attention using $M$ (`grp_mode='bundled'`; $B = 1$ under `same` where it reduces to uniform pooling, $B = 2$ under `balanced`/`imbalanced` as the sign-aware oracle ceiling).

### Training

| Setting | Value |
| :--- | :--- |
| **Loss** | MSE |
| **Dropout** | `0` |
| **LayerNorm** | `off` (`use_norm=False`) |
| $d_k = d_v$ | `64` |
| **Optimizer** | Adam, learning rate $5 \times 10^{-3}$ |
| **Batch size** | $\min(1024, \max(32, n/25))$ (small $n$ still gets about 20 steps per epoch) |
| **Learning-rate decay** | `ReduceLROnPlateau`, factor `0.5`, patience `5`, min $10^{-5}$ |
| **Early stopping** | patience `15`, restore best weights |
| **Max epochs** | `500` |
| **Speed** | `steps_per_execution=32`, `jit_compile=True` |

Learning-rate decay matters at large $n$: without it, Adam's noise floor can make the coefficient error level off and mimic structural error. For the `imbalanced` regime, logging test MSE separately for the positive-loading majority and negative-loading minority channels (in addition to overall MSE) directly isolates the sign-mismatch penalty of `Chronos_2_pooling`.

### Results

* Pooling helps in the case when all lambda equals (mode = same);
* Even when there is a sign-mismatch, then pooling hurts.

![Q3 Summary Grid](results_chronos_Q3/summary_Q3_grid.png)

## 6.3 Question: Under a stationary $\mathrm{VAR}(p)$ DGP with Q3-style same-sign versus opposite-sign coupling, how do uniform cross-channel pooling (`Chronos_2_pooling`) and standard learned softmax attention (`Chronos_2_standard`) compare against a well-specified multivariate linear OLS estimator (`linear`) as covariate count $N$ and sample size $n$ grow?

### Experiment Grid

|**Factor**|**Values**|
|---|---|
|**Data regime (`case`)**|`dependent` ($\mathrm{VAR}(p)$ via `Data_Generator_chronos_VAR`; parameters $N$, `lam`, `lambda_mode`, `neg_frac`)|
|**AR type (`ar_type`)**|`R2` (base lag coefficients $\rho_{1:p}$, $p = 1$)|
|**Sign / loading regime (`lambda_mode`)**|`same` (all $+1$); `balanced` ($50\%\, +1 / 50\%\, -1$); `imbalanced` ($80\%\, +1 / 20\%\, -1$, `neg_frac` $= 0.2$)|
|**Coupling magnitude (`lam`)**|$\lambda = 0.75$|
|**Covariate count ($N$)**|$N \in \{10, 20, 50\}$ (even and divisible by $5$ for exact `balanced` and `imbalanced` splits)|
|**Window / patching**|Lookback $T = {10, 20, 50}$, patch length $L_p = 5$ ($P = T / L_p = 4$), horizon $S = 1$|
|**Data seed**|`12345`, `56789`, `12`|
|**Init seed**|`0`, `1`, `2` (`Chronos_2_*`); `0` (`linear`, deterministic)|
|**Series length** $n$|`500`; `1000`; `5,000`; `10,000`; `50,000`|
|**Model**|`Chronos_2_standard`, `Chronos_2_pooling`, `linear`|
|**Model configs**|`1` block; `1` / `3` attention heads (`Chronos_2_*`); `n_blocks = 0`, `n_heads = 0` (`linear`)|

### Data (`Data_Generator_chronos_VAR`)

- **Process:** Stationary $N$-dimensional $\mathrm{VAR}(p)$ series $x_t = \sum_{\ell=1}^{p} A_\ell x_{t-\ell} + \varepsilon_t$ with burn-in `2,000`, innovation scale $\sigma = 1.0$, and lag order fixed at $p = 5$ (kept separate from lookback $T = 20$).
    
- **Lag matrices:** $A_\ell = \rho_\ell \left((1 - \lambda^2) I_N + \frac{\lambda^2}{N} s s^\top\right)$ for $\ell = 1, \dots, p$, where $\rho_{1:p}$ are the stationary `R2` coefficients and $s \in \{+1, -1\}^N$ is the channel sign vector (preserving `R2` stationarity with companion spectral radius $< 1$).
    
- **Correlated innovations:** $\varepsilon_t = u_t \boldsymbol{\lambda} + \sqrt{1 - \boldsymbol{\lambda}^2} \odot e_t$, where $\boldsymbol{\lambda} = \lambda s$, $u_t \sim \mathcal{N}(0, \sigma^2)$, and $e_t \sim \mathcal{N}(0, \sigma^2 I_N)$, yielding $\Sigma_\varepsilon = \sigma^2\left(\boldsymbol{\lambda}\boldsymbol{\lambda}^\top + \mathrm{diag}(1 - \boldsymbol{\lambda}^2)\right)$.
    
- **Sign regimes (`lambda_mode`, $\lambda = 0.75$):**
    
    - **`same`:** $s_j = +1$ for all $j$ ($M \in \{0, 1\}^{N \times 1}$). Cross-channel lag effects are uniform and positive, favoring mean pooling.
        
    - **`balanced`:** $N/2$ channels with $+1$ and $N/2$ with $-1$ ($M \in \{0, 1\}^{N \times 2}$). Opposite-sign channels cancel under uniform pooling.
        
    - **`imbalanced`:** $(1 - \text{neg\_frac}) N$ channels with $+1$ and $\text{neg\_frac}\cdot N$ with $-1$ ($M \in \{0, 1\}^{N \times 2}$). Tests sign-mismatch bias on the minority channels.
        
- **Split:** Chronological split—80% train, 20% test (separated by embargo $T + S + 1$); the last 10% of train is used as validation for `Chronos_2_*`, while `linear` fits on the full training split.
    
- **Input / Target shapes:** $X \in \mathbb{R}^{T \times N}$, $Y \in \mathbb{R}^{S \times N}$ (`float32`). Non-overlapping patching ($T \to P \times L_p$) is performed inside `Chronos_2_rep.call()`.
    

### Models (`Chronos_2_rep` & `linear`)

- **Chronos-2 backbone:** `n_blocks = 1` block of `[TimeAttention_Layer -> GrpAttention_Layer]` with `h` $\in \{1, 3\}$ heads per layer, no embeddings, no positional encoding, no FFN, and no future masking, followed by a shared per-variate linear head $W_S \in \mathbb{R}^{T \times S}$.
    
    - `Chronos_2_standard`: $N \times N$ learned softmax group attention (`grp_mode='standard'`).
        
    - `Chronos_2_pooling`: $A_{\text{grp}} = \frac{1}{N}\mathbf{1}_N \mathbf{1}_N^\top$ uniform cross-variate mean pooling (`grp_mode='pooling'`).
        
- **`linear` (Multivariate OLS):** Direct multi-horizon linear regression with intercept, flattening $X \in \mathbb{R}^{T \times N} \to \mathbb{R}^{TN}$ and $Y \in \mathbb{R}^{S \times N} \to \mathbb{R}^{SN}$ and solving $\hat{W} = \arg\min_W \Vert{}[1, X_{\text{tr}}] W - Y_{\text{tr}}\Vert{}_F^2$ in `float64` via `np.linalg.lstsq` (`n_params` $= (TN + 1) \cdot SN$).
    

### Training

|**Setting**|**Value**|
|---|---|
|**Loss**|MSE|
|**Dropout**|`0` (`Chronos_2_*`)|
|**LayerNorm**|`off` (`use_norm=False`)|
|$d_k = d_v$|`64` (`Chronos_2_*`)|
|**Optimizer (`Chronos_2_*`)**|Adam, learning rate $5 \times 10^{-3}$|
|**Solver (`linear`)**|Closed-form OLS via `np.linalg.lstsq` (`epochs_run = 1`, CPU-only, `gpu_peak_mb = 0.0`)|
|**Batch size**|$\min(1024, \max(32, n/25))$|
|**Learning-rate decay**|`ReduceLROnPlateau`, factor `0.5`, patience `5`, min $10^{-5}$|
|**Early stopping**|patience `15`, restore best weights (`min_delta = 1e-8`)|
|**Max epochs**|`500`|
|**Speed**|`steps_per_execution=32`, `jit_compile=True`|

Because the DGP is a finite-order $\mathrm{VAR}(p)$ with $p = 5 \le T = 20$, `linear` is well-specified and asymptotically achieves the Bayes-optimal MSE floor as $n \to \infty$, while its $(TN + 1)SN$ parameter count exposes finite-sample variance at large $N$ and small $n$ (e.g., $N = 50, n = 5{,}000$). Logging `mse_pos` and `mse_neg` separately alongside `mse_all` preserves the Q3 diagnostic for sign-mismatch penalties in the `balanced` and `imbalanced` regimes.

### Results

* Pooling helps in all cases where n is small;
* It is matching Ridge/ LASSO OLS estimator;
* The results extend to non-linear DGP.

![Q3_1 Summary Grid](results_chronos_Q3_1/summary_Q3_2_heatmap_gap.png)
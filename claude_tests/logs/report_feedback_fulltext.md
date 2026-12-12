Overall: Explanation is very scattered, there is too much jargon, and it\'s hard to get an intuition of what the results mean. It is hard to read and understand what is going on and what to take away from the results. It is incredibly unstructured.

# Summary

- Scored heuristic causality measures against normalised Liang--Kleeman information flow (LKIF).

- Two grids are used: a wide grid that includes weak coupling and slow drivers, and a default grid inside the region where CCC resolves the direction (K ≥ 1, μ ≥ 0.5).

> Doesn't make sense, keep exposition in mind. What comes first? State in the direction of discovery, that on the original wide grid CCC failed at low K so two different grids were used. Also, use a term other than "default" maybe narrow?

- **GC gives the best rank order on the wide grid and never confuses the direction.** Kendall τ is +0.63 to +0.67; CCM comes close (+0.61). On the default grid it falls to +0.31, where the truth spans only 0.411 to 0.515.

> What does this line even mean?

- **CCC agrees less well and mistakes the direction.** τ is +0.33 on the wide grid and +0.39 on the default grid. The reverse value is larger at 51 % and 16 % of points, mostly at small K and small μ. A longer CCC window does not change this.

- **Kraskov TE does not reproduce the order on the default grid.** τ is −0.02. Its trial-shuffle significance test flags the null direction at 93 % of the tested points, so that test is not valid here.

> Explain, don't get it.

- **PCMCI and CCM.** PCMCI gives τ = +0.40 on the wide grid and +0.13 on the default grid. CCM ranks well (+0.61 wide, +0.83 outside the CCC box), but its reverse skill is the larger one at 60 % to 68 % of points, so it does not give the direction. PCMCI\'s test keeps the 5 % false-positive level once corrected for its two lags; CCM\'s tests find dependence in both directions.

> Explain, don't get it.

- **Outside the CCC box, CCC fails completely.** τ is −0.41, and the reverse value is the larger one at 100 % of points.

- **Agreement depends on the settings, not only on the estimator.** GC\'s τ on the default grid rises from −0.17 to +0.62 as the noise power goes from 0.01 to 1, and from +0.24 to +0.58 as Δt goes from 0.05 to 0.4. The lag-2 GC estimate is about 22 times the exact GC of the model.

- **Along with the damping β, the measures disagree with LKIF.** The normalised LKIF changes little along β. GC, TE and CCC fall steeply with β, and the raw LKIF rises.

# Logic

The system is a damped oscillator (x₁, v₁) that a second oscillator (x₂, v₂) drives in one direction with coupling μ. With the state x = (x₁, v₁, x₂, v₂)ᵀ it is the linear SDE

$dx = A\, x\, dt + B\, dW,\quad G = BB^{T} = diag(0,\, q_{1},\, 0,\, q_{2})$

$A = \left( 0\ 1\ 0\ 0,\  - 1\  - \beta\  - \mu K^{2}\ 0,\ 0\ 0\ 0\ 1,\ 0\ 0\  - K^{2}\  - \beta_{2}\  \right),\quad$

The grid parameters are the damping β, the frequency ratio K and the coupling μ.

For a linear system the LKIF has a closed form in the covariance Σ(t), which follows the moment ODE

$\frac{d\Sigma}{dt} = A\Sigma + \Sigma A^{T} + G,\quad\quad\Sigma(0) = diag\left( \sigma_{0}^{2} \right)$

The raw flow from component i to component j, its normalisation, and the benchmark target are

$T_{i \rightarrow j} = A_{ji}\,\frac{\Sigma_{ji}}{\Sigma_{jj}},\quad\quad\tau_{i \rightarrow j} = \frac{\left| T_{i \rightarrow j} \right|}{\sum_{k}^{}\left| T_{k \rightarrow j} \right| + \frac{G_{jj}}{2\Sigma_{jj}}},\quad\quad\tau ‾ = \frac{1}{t_{1} - t_{0}}\int_{t_{0}}^{t_{1}}\tau_{x_{2} \rightarrow v_{1}}(t)\, dt$

The coupling enters only through $A_{v_{1}x_{2}} = - \mu K^{2}$. The reverse flow is the false-positive null: it is zero at every grid point, because

$T_{v_{1} \rightarrow x_{2}} = A_{x_{2}v_{1}}\,\frac{\Sigma_{v_{1}x_{2}}}{\Sigma_{x_{2}x_{2}}} = 0\quad\quad since\quad\quad A_{x_{2}v_{1}} = 0$

The data are the exact discretisation of the SDE at interval Δt, a VAR(1) process with no integration error:

$x_{k + 1} = \Phi\, x_{k} + \varepsilon_{k},\quad\quad\Phi = e^{A\Delta t},\quad\quad\varepsilon_{k} \sim N(0,\, Q),\quad\quad Q = \int_{0}^{\Delta t}e^{As}\, G\, e^{A^{T}s}\, ds$

Its ensemble mean and covariance are exactly those of the truth, so data and truth describe the same process. Each grid point has R realisations from random initial conditions. The driver is undamped (β₂ = 0), so the process is not stationary, and every estimator works on the ensemble-demeaned data

Why is the mean being subtracted ???

${\widetilde{x}}_{k}^{(r)} = x_{k}^{(r)} - \frac{1}{R}\sum_{r' = 1}^{R}x_{k}^{(r')}$

$\beta = \ \frac{b}{m_{1}\ {\omega^{2}}_{0}}$

$K\  = \ \frac{\omega^{2}}{{\omega^{2}}_{0}}$

$\mu = \ \frac{m_{2}}{m_{1}}$

## Estimators:

- **GC**: for target y, source s and conditioning set S (all other variables; S = ∅ for bivariate GC) at lag p = 2, ${GC}_{s \rightarrow y \mid S} = ln\left( \sigma_{red}^{2}/\sigma_{full}^{2} \right)$, where $\sigma_{full}^{2}$ and $\sigma_{red}^{2}$ are the least-squares residual variances of $y_{t}$ on lags 1, ..., p of S ∪ {s} and of S, pooled over realisations.

- **Gaussian TE**: $TE = \frac{1}{2}\, GC$ for Gaussian processes. Its rank order is the same as GC, so it is not shown separately.

- **TE (Kraskov)**: ${TE}_{s \rightarrow y} = I\left( y_{t};\, s_{t - 1:t - p} \mid y_{t - 1:t - p},\, c_{t - 1:t - p} \right)$, estimated with IDTxl\'s Kraskov estimator (k = 4) at p = 2. c are the other variables, so it is the counterpart of conditional GC.

- **CCC**: for window w with past segments Xₚ, Yₚ and the target\'s present segment ΔY, ${CCC}_{w} = \left\lbrack ETC(Y_{p} \oplus \Delta Y) - ETC(Y_{p}) \right\rbrack - \left\lbrack ETC(X_{p} \oplus \Delta Y,\mspace{6mu} Y_{p} \oplus \Delta Y) - ETC(X_{p},\, Y_{p}) \right\rbrack$, averaged over windows; ⊕ is concatenation and ETC the normalised Effort-To-Compress. The settings are past / present / jump / bins. The JAX implementation matches the MATLAB reference exactly.

- **PCMCI**: The value is $\max_{\ell \in \{ 1,2\}}\left| \rho\left( s_{t - \ell},\, y_{t} \mid P(y_{t}),\, P(s_{t - \ell}) \right) \right|$, the momentary conditional independence (MCI) partial correlation given the parents 𝒫 chosen by the PC stage.

> Don't get it, explain.

- **CCM**: $\rho_{s \rightarrow y} = corr\left( s_{t},\,{\widehat{s}}_{t} \right),\quad{\widehat{s}}_{t} = \sum_{i = 1}^{E + 1}w_{i}\, s_{t_{i}},\quad w_{i} \propto e^{- d_{i}/d_{1}}$, where $t_{i}$ are the E + 1 nearest neighbours of $M_{y}(t) = \left( y_{t},\, y_{t - \delta},\,\ldots,\, y_{t - (E - 1)\delta} \right)$ outside a Theiler window, with E = 4 and δ = 4 samples; averaged over realisations.

> Don't get it, explain.

## Scoring:

The score is Kendall\'s $\tau_{b}$ between the estimator $\widehat{S}$ and the truth $\tau ‾$ over the N grid points:

$\tau_{b} = \frac{n_{c} - n_{d}}{},\quad\quad n_{0} = \frac{N(N - 1)}{2}$

where $n_{c}$ and $n_{d}$ count the concordant and discordant pairs and $n_{1}$, $n_{2}$ the pairs tied in each variable. The per-axis τ is the same statistic along one parameter with the other two fixed; the mean and standard deviation over the slices are reported. A direction error at grid point g is a larger reverse value, and its rate is

$f = \frac{1}{N}\sum_{g = 1}^{N}1\left\lbrack {\widehat{S}}_{v_{1} \rightarrow x_{2}}(g) > {\widehat{S}}_{x_{2} \rightarrow v_{1}}(g) \right\rbrack$

What is S, S hat? Please explain.

Each figure that varies a parameter shows β, K and μ in the same way. The shaded bands are ±1 standard deviation over the grid points that share the plotted value. Each grid-point value is already a mean over realisations.

  ------------------------------------------------------------------------------------------------------------------------------------------
                                     **Wide, short**     **Wide, long**       **Default**          **Stationary**       **Outside box**
  ---------------------------------- ------------------- -------------------- -------------------- -------------------- --------------------
  Grid (β × K × μ)                   5 × 5 × 5           5 × 5 × 5            6 × 6 × 6            6 × 6 × 6            6 × 6 × 6

  β range                            0.25--2.25          0.25--2.25           0.25--2.25           0.25--2.25           0.25--2.25

  K range                            0.4--2.2            0.4--2.2             1.0--2.6             1.0--2.6             0.3--0.9

  μ range                            0.25--2.25          0.25--2.25           0.5--2.5             0.5--2.5             0.05--0.45

  Time span, samples                 60, 600             150, 1500            150, 1500            150, 1500            150, 1500

  Realisations                       10                  8                    40                   40 (CCC 10)          40 (CCC 10)

  Driver damping β₂                  0                   0                    0                    0.1, stationary      0

  CCC past / present / jump / bins   200 / 20 / 50 / 8   640 / 64 / 200 / 8   640 / 64 / 200 / 8   640 / 64 / 200 / 8   640 / 64 / 200 / 8
  ------------------------------------------------------------------------------------------------------------------------------------------

All runs use noise q₁ = q₂ = 0.1 and Δt = 0.1, except the sensitivity runs in Results 5.

# Results

## 1. Overview of all grids

Figure 1 shows $\tau_{b}$ (left) and the direction-error rate $f$ (right) for every estimator and grid.


*Figure 1. Global Kendall τ against LKIF (left) and the share of grid points where the reverse value exceeds the forward value (right), for every estimator and grid. Bivariate GC has no reverse value.*

Three patterns stand out: GC never confuses the direction and gives the best order on the wide grids. CCC and CCM confuse the direction often; CCM ranks well but its reverse skill is usually the larger one. All estimators agree less on the default grid, where $\tau ‾ \in \lbrack 0.411,\, 0.515\rbrack$, against $\lbrack 0.025,\, 0.511\rbrack$ on the wide grid.

The stationary route damps the driver (β₂ = 0.1) and scores against the LKIF at the stationary covariance; GC and TE agree better there than on the transient default grid. The outside-box grid lies below both CCC limits (K 0.3 to 0.9, μ 0.05 to 0.45): bivariate GC (+0.90) and CCM (+0.83) give the best order, PCMCI gives none, and CCC reverses the order, with the reverse value larger at every point.


*Figure 2. Mean Kendall τ along each parameter with the other two fixed, for every estimator and grid.*

Along the coupling μ, almost every estimator follows the truth. Along the damping β, most estimators have the opposite order to the normalised LKIF, and along K the result depends on the grid. Against the raw (unnormalised) LKIF the picture changes: conditional GC falls to τ = +0.18 / +0.09 on the wide grid, while bivariate GC stays at +0.47 / +0.45.

## 2. Wide grid

The wide grid includes weak coupling and slow drivers (K from 0.4, μ from 0.25). The figures show the long run; the short run is similar.


*Figure 3. Grid points ordered by the LKIF truth (green). Coloured dots are the forward values, the coloured line their moving average, and grey dots the reverse values on the same scale. A good estimator rises with the green line and keeps the grey dots low. Wide grid, long run.*


*Figure 4. All measures against the damping β, wide grid, long run. Mean ± 1 sd over K and μ.*


*Figure 5. All measures against the frequency ratio K, wide grid, long run. Mean ± 1 sd over β and μ.*


*Figure 6. All measures against the coupling μ, wide grid, long run. Mean ± 1 sd over β and K. Figures 4 to 6 use the same y-axis for each measure.*

The β disagreement is the main open question. Normalisation does not explain it: GC also disagrees with the raw flow, which rises with β while GC falls.


*Figure 7. Share of the 25 grid points at each value where the reverse value exceeds the forward value, wide grid, both runs. Lines at 0 overlap.*

CCC\'s direction errors sit at small K and small μ: at K = 0.4 the reverse value is larger at every point, and the largest reverse values (+0.28 and +0.32) occur where the forward CCC is near zero. On part of the grid CCC improves: for K ≥ 1.3, τ = +0.51 and the forward value is larger at 73 % of points.

## 3. Default grid (inside the CCC box)

The default grid keeps K ≥ 1 and μ ≥ 0.5, where CCC resolves the direction on the wide grid, and uses 40 realisations.


*Figure 8. Grid points ordered by the LKIF truth, default grid. Same layout as the wide-grid version.*


*Figure 9. All measures against the damping β, default grid. Mean ± 1 sd over K and μ.*


*Figure 10. All measures against the frequency ratio K, default grid. Mean ± 1 sd over β and μ.*


*Figure 11. All measures against the coupling μ, default grid. Mean ± 1 sd over β and K. Figures 9 to 11 use the same y-axis for each measure.*

Along μ the order is good for GC (+1.00), TE (+0.96), CCC (+0.87) and CCM (+0.87), and weaker for PCMCI (+0.40). Along β and K the truth hardly changes on this grid, and no estimator follows it.


*Figure 12. Share of the 36 grid points at each value where the reverse value exceeds the forward value, default grid. Lines at 0 overlap.*

## 4. CCC settings and window length


*Figure 13. Forward and reverse CCC for seven window and bin settings at one strongly coupled point (β = 0.5, K = 1.3, μ = 2.0). One realisation, so there is no standard deviation.*

Equal windows (90 / 90 / 90 / 16) give almost no separation between the directions; settings with the present window much shorter than the past separate them well, and two bins are too few. With a good setting, CCC orders six coupling values at this point perfectly (τ = +1.0 for three settings, forward 4 to 6 times the reverse), but only after averaging over realisations.

A longer past window does not fix CCC\'s direction errors.

Yet the error profile does not change (Figure 7), and global τ moves only from +0.330 to +0.334. The window length changes the size and sign of CCC, not its order.

## 5. Exact GC and the lag order

The data model is the VAR(1) above, so GC has an exact value without regression. Let $C_{S}$ select the variables in a set S, and let $z_{k} = C_{S}x_{k}$. The innovation variance of y given the whole past of z comes from a Kalman filter with noise-free observations, started from the initial covariance:

$S_{k} = C_{S}P_{k|k - 1}C_{S}^{T},\quad\Gamma_{k} = P_{k|k - 1}C_{S}^{T}S_{k}^{+},\quad P_{k|k} = P_{k|k - 1} - \Gamma_{k}C_{S}P_{k|k - 1},\quad P_{k + 1|k} = \Phi P_{k|k}\Phi^{T} + Q,\quad P_{0| - 1} = \Sigma(0)$

$S_{k}$ is the covariance of the innovation $z_{k} - E\left\lbrack z_{k} \mid z_{0},\ldots,z_{k - 1} \right\rbrack$ and $S_{k}^{+}$ its pseudo-inverse. The filter is time-varying, so it covers the transient. With $\omega_{k}^{2}(S) = \lbrack S_{k}\rbrack_{yy}$, the exact GC pools the same steps k = p, ..., T − 1 as the estimator:

$F_{s \rightarrow y \mid S} = ln\frac{\sum_{k = p}^{T - 1}\omega_{k}^{2}(S)}{\sum_{k = p}^{T - 1}\omega_{k}^{2}(S \cup \{ s\})}$

For conditional GC, S ∪ {s} holds every variable, so $z_{k} = x_{k}$ and $\omega_{k}^{2} = Q_{yy}$ for k ≥ 1: the VAR(1) innovation is $\varepsilon_{k}$. The regression estimator replaces the infinite past by p lags, so its reduced residual variance can only be larger and, up to sampling error,

$\sigma_{red}^{2}(p)\mspace{6mu} \geq \mspace{6mu}\frac{1}{T - p}\sum_{k = p}^{T - 1}\omega_{k}^{2}(S),\quad\quad GC(p)\mspace{6mu} \downarrow \mspace{6mu} F\quad(p \rightarrow \infty)$

Completely unnecessary, just say GC is closed form and state the formula.


*Figure 14. Left: Kendall τ of the GC estimate against LKIF for each lag order; the line marks the exact GC. Right: estimate divided by the exact GC, geometric mean ± 1 sd over the 216 grid points (log scale).*

The lag-2 estimate is about 22 times the exact GC (median F = 0.011 nats), and the ratio falls slowly with the lag. Without x₂, the reduced model must rebuild it from v₂ through $x_{2}(t) = x_{2}(t_{0}) + \int_{t_{0}}^{t}v_{2}(s)\, ds$, which needs the whole past, so a short lag overstates the information in x₂. The order still improves with the lag, from +0.13 at lag 1 to +0.51 at lag 8, above the exact GC\'s +0.35. The exact reverse GC is zero to 2.8 × 10⁻¹⁴.

## 6. Sensitivity to noise, sampling interval and realisations

Each sweep changes one setting on the default grid and keeps the others. CCC enters only the realisation sweep, which uses subsets of the default run, because its windows are fixed in samples.

Why is CCC not in the noise power and sampling interval? It WILL change value. If it remains constant let me see that.


*Figure 15. Global Kendall τ against LKIF on the default grid as one setting changes: noise power, sampling interval and number of realisations.*

Agreement rises with the noise power (GC from −0.17 to +0.62) and with Δt (GC from +0.24 to +0.58). At a fixed lag the regression sees the past window $\ell_{past} = p\,\Delta t$, so a larger Δt acts like a higher lag order (Results 5). GC and CCC are converged at 10 realisations; Kraskov TE still changes at 80, because its bias falls with the number of pooled samples $N = R\,(T - p)$.

## 7. Significance tests and false positives

Default grid, level 0.05 at every point, no correction for multiple tests. A significant forward result is a detection; a significant reverse result is a false positive. The χ² test uses the likelihood-ratio statistic of GC under the null:

$N \cdot GC\mspace{6mu} \sim \mspace{6mu}\chi_{p}^{2},\quad\quad N = R\,(T - p)$

Trial-shuffle surrogates take the source from another realisation, $s^{(r)} \rightarrow s^{((r + j)\, mod\, R)},\mspace{6mu} j = 1,\ldots,J$ with J = 19, which keeps each series\' dynamics and breaks the coupling. The surrogate p-value and its smallest possible value are

What is s\^(r) here??

$p = \frac{1 + \#\{ j:{\widehat{S}}_{j} \geq {\widehat{S}}_{obs}\}}{J + 1},\quad\quad p_{\min} = \frac{1}{20} = 0.05$

so a surrogate test rejects when p ≤ 0.05.

Please use a common significance test. If the trial-shuffle surrogate works for everything USE THAT.


*Figure 16. Share of grid points significant at 0.05 in the forward (filled) and reverse (blank) direction, for each test. Default grid; the TE test covers a 3 × 3 × 3 sub-grid. PCMCI p-values are Bonferroni-corrected for its two lags.*

GC\'s false-positive rate is near the nominal 5 %, and CCC\'s false positives sit at small K and small μ. The trial-shuffle test fails for Kraskov TE (93 % false positives): shuffling makes the source independent of the conditioning variables, which changes the estimator\'s bias, so the observed reverse TE exceeds every surrogate at most points.

PCMCI gives an analytic p-value for each lag, and the stored value is their minimum. Under the null the minimum of two p-values falls below α too often, so the test rejects only when the corrected value is below α:

$P\left( min(p_{1},p_{2}) \leq \alpha \right) \approx 1 - (1 - \alpha)^{2} = 0.0975,\quad\quad reject\ when\quad 2\, min(p_{1},p_{2}) \leq \alpha$

The corrected false-positive rate is 5.1 % on the default grid (11.1 % uncorrected) and 4.8 % to 8.0 % on the other grids. PCMCI detects the link at 78 % of default-grid points, 80 % on the stationary grid and 42 % to 48 % on the wide grids. Outside the CCC box it detects 7.9 %, close to its 5.1 % false-positive rate there.

CCM skill is high in both directions ($\rho \geq 0.83$ at every point), so a test against zero says nothing. CCM uses the trial-shuffle surrogates of GC, and a paired t-test on the per-realisation difference

$d_{r} = \rho_{x_{2} \rightarrow v_{1}}^{(r)} - \rho_{v_{1} \rightarrow x_{2}}^{(r)},\quad\quad t = \frac{d‾}{s_{d}/}\mspace{6mu} \sim \mspace{6mu} t_{R - 1}$

The surrogates are significant at every point in both directions: shuffling breaks the shared dynamics, and every surrogate skill (0.47 to 0.81) is below every observed skill. The surrogate test therefore finds dependence, not its direction. The paired test favours the reverse direction at 64 % of points and the forward direction at 28 %, as the direction errors in Figure 1 suggest.


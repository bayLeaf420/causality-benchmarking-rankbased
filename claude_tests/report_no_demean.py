"""Rebuild docs/Results_Report.docx on the no-demeaning results (results_no_demean/), from the pre-feedback copy.

Same structure as report_apply_feedback.py (supervisor feedback applied), with every number from
docs/report_numbers.json written by `python -m lkif_rank_causal_bench numbers --results results_no_demean`,
the demeaning paragraphs replaced, the significance section removed, and all figures redrawn.

The body is rebuilt from a list of blocks. Existing paragraphs (equations, figures,
captions, the table, headings) are reused by w14:paraId, optionally with text
replaced inside one run; new paragraphs copy the formatting of a template
paragraph (body, bullet, caption, centred equation) and get their Office Math from
pandoc. The red reviewer comments are left out and the red shading is cleared.
Three figures are swapped for redrawn versions (width kept, height from the image).

    python claude_tests/report_no_demean.py docs/_edit/unpacked
"""

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pypandoc
from PIL import Image

ROOT = Path(sys.argv[1])
DOC = ROOT / "word" / "document.xml"
FIGS = Path("docs/figures")
IMAGES = {
    pid: FIGS / f"{name}.png"
    for pid, name in {
        "0000006F": "overview",
        "00000073": "overview_axes",
        "00000078": "wide_sorted_by_truth",
        "0000007A": "wide_trend_beta",
        "0000007C": "wide_trend_K",
        "0000007E": "wide_trend_mu",
        "00000081": "wide_reverse_fraction",
        "00000086": "box_sorted_by_truth",
        "00000088": "box_trend_beta",
        "0000008A": "box_trend_K",
        "0000008C": "box_trend_mu",
        "0000008F": "box_reverse_fraction",
        "00000092": "ccc_window_sweep",
        "0000009F": "gc_lag_statespace",
        "000000A5": "sensitivity",
    }.items()
}


def M(tex: str) -> tuple[str, str]:
    """Inline maths segment."""
    return ("m", tex)


def B(text: str) -> tuple[str, str]:
    """Bold segment."""
    return ("b", text)


def keep(pid: str, *repl: tuple[str, str]) -> tuple:
    """Reuse a paragraph, replacing text inside single runs."""
    return ("keep", pid, repl)


def P(*segs) -> tuple:
    """New body paragraph."""
    return ("p", "body", segs)


def BUL(*segs) -> tuple:
    """New bullet paragraph."""
    return ("p", "bullet", segs)


def EQ(tex: str) -> tuple:
    """New centred display equation."""
    return ("eq", tex)


def cap(pid: str, old_no: int, new_no: int, *repl: tuple[str, str]) -> tuple:
    """Reuse a caption with a new figure number."""
    return keep(pid, (f"Figure {old_no}.", f"Figure {new_no}."), *repl)


NARROW = ("default grid", "narrow grid")

BLOCKS = [
    keep("00000001"),
    # ---------------------------------------------------------------- summary
    keep("00000003"),
    BUL(B("Question."), " Five common causality measures are compared with the exact information flow of a linear "
        "two-oscillator model, the normalised Liang–Kleeman information flow (LKIF). Two properties are checked at "
        "each point of a parameter grid: whether a measure orders the points as LKIF does, scored with Kendall τ "
        "(+1 same order, 0 unrelated, −1 reversed), and whether it gives the larger value to the true direction "
        "(the true reverse flow is exactly zero)."),
    BUL(B("On a wide grid, GC agrees best and never mistakes the direction."), " GC's τ is +0.64 to +0.67. CCM "
        "orders the points almost as well (+0.56 to +0.59) but gives the larger value to the wrong direction at 58 % "
        "to 59 % of points. CCC agrees less (+0.33) and mistakes the direction at half of the points, mostly where the "
        "coupling μ is weak or the driver is slow (small K). A longer CCC window does not change this."),
    BUL(B("Where CCC gets the direction right, every measure agrees less."), " A second, narrow grid was placed in "
        "that region (K ≥ 1, μ ≥ 0.5). Its true flows lie close together (0.41 to 0.52, against 0.03 to 0.51 on the "
        "wide grid), so small estimation errors reorder the points. CCC agrees best there (+0.39), ahead of GC "
        "(+0.32) and CCM (+0.22); PCMCI (+0.10) and Kraskov TE (−0.05) hardly agree. Most of the agreement comes from "
        "the coupling μ alone, and CCC still mistakes the direction at 16 % of points."),
    BUL(B("Below that region, CCC reverses the order."), " On a third grid with K < 1 and μ < 0.5, CCC's τ is −0.41 "
        "and its reverse value is the larger one at every point, while bivariate GC (+0.90) and CCM (+0.83) order "
        "the points best."),
    BUL(B("No measure follows LKIF along the damping β."), " The normalised LKIF changes little with β, while GC, TE "
        "and CCC fall steeply and the raw LKIF rises. The cause is not known."),
    BUL(B("The settings matter as much as the measure."), " On the narrow grid, every measure agrees better as the "
        "noise power rises: from q = 0.01 to 1, CCC's τ goes from −0.07 to +0.65 and GC's from −0.07 to +0.62. A "
        "larger sampling interval helps GC (+0.25 to +0.62 from Δt = 0.05 to 0.4) but not CCC (+0.34 to +0.39)."),
    BUL(B("All five measures see the same raw series."), " Subtracting the ensemble mean first, as an earlier "
        "version did for GC, TE, PCMCI and CCM, changes τ by at most 0.08, except for CCM on the narrow grid (+0.33 "
        "instead of +0.22)."),
    # ---------------------------------------------------------------- set-up
    keep("00000011", ("Logic", "Set-up")),
    keep("00000012"),
    keep("00000013"),
    # the three equations below lost their matrix / square roots in the Google Docs export; regenerated
    EQ(r"A = \begin{pmatrix}0 & 1 & 0 & 0\\ -1 & -\beta & -\mu K^{2} & 0\\ 0 & 0 & 0 & 1\\ 0 & 0 & -K^{2} & -\beta_{2}\end{pmatrix}"),
    keep("00000015", ("The grid parameters are the damping β, the frequency ratio K and the coupling μ.",
                      "The grid parameters are the damping β, the frequency ratio K and the coupling μ:")),
    keep("00000021"),
    keep("00000022"),
    keep("00000023"),
    keep("00000016"),
    keep("00000017"),
    P("The raw flow from component i to component j, its normalised form, and the benchmark truth L (the normalised "
      "flow from x₂ to v₁, averaged over the record) are"),
    EQ(r"T_{i\rightarrow j} = A_{ji}\,\frac{\Sigma_{ji}}{\Sigma_{jj}},\qquad "
       r"\tilde{T}_{i\rightarrow j} = \frac{\left|T_{i\rightarrow j}\right|}{\sum_{k}\left|T_{k\rightarrow j}\right| "
       r"+ \frac{G_{jj}}{2\Sigma_{jj}}},\qquad "
       r"L = \frac{1}{t_{1}-t_{0}}\int_{t_{0}}^{t_{1}}\tilde{T}_{x_{2}\rightarrow v_{1}}(t)\,dt"),
    keep("0000001A", (". The reverse flow is the false-positive null: it is zero at every grid point, because",
                      ". The reverse flow, from v₁ to x₂, is zero at every grid point, because")),
    keep("0000001B"),
    keep("0000001C"),
    keep("0000001D"),
    P("Each grid point has R realisations, each started from a random initial state with mean (1, 0, −1.3, 0) and "
      "standard deviation 0.25 in every component. Data and truth therefore have the same mean and covariance at "
      "every time."),
    P("Because the initial mean is not zero, every realisation contains the same deterministic oscillation, the "
      "ensemble mean ", M(r"m_{k+1} = \Phi\, m_{k}"), ", with the noise-driven fluctuations on top of it. The mean "
      "is not small: its root-mean-square size is typically 0.85 times the spread across realisations. All five "
      "estimators receive these raw series, so they see identical data."),
    P("The LKIF depends only on the covariance Σ(t), that is, on the fluctuations, and not on the mean, so the "
      "estimators also see a deterministic component that the truth does not measure. Subtracting the ensemble "
      "mean at each time would remove it. Done for GC, TE, PCMCI and CCM, that subtraction changes the global τ "
      "by at most 0.08, except for CCM on the narrow grid (+0.33 instead of +0.22), and the direction errors by at "
      "most 4 percentage points. A zero initial mean would remove the question, since the mean would then stay "
      "zero."),
    # ---------------------------------------------------------------- estimators
    keep("00000024", ("Estimators:", "Estimators")),
    P("Each estimator returns one value for the forward direction (x₂ → v₁) and one for the reverse direction "
      "(v₁ → x₂) at every grid point."),
    BUL(B("GC"), ": how much better the target y is predicted from its own past when the past of the source s is "
        "added. With conditioning set S (all other variables for conditional GC, S = ∅ for bivariate GC) and lag "
        "p = 2, ", M(r"GC_{s\rightarrow y\mid S} = \ln\left(\sigma^{2}_{\mathrm{red}}/\sigma^{2}_{\mathrm{full}}\right)"),
        ", where ", M(r"\sigma^{2}_{\mathrm{full}}"), " and ", M(r"\sigma^{2}_{\mathrm{red}}"), " are the "
        "least-squares residual variances of ", M("y_{t}"), " on lags 1, …, p of y, S and s, and of y and S alone, "
        "pooled over realisations."),
    keep("00000026"),
    BUL(B("TE (Kraskov)"), ": the same question as conditional GC, answered with a nearest-neighbour estimate of "
        "conditional mutual information instead of a linear regression, so it also captures non-linear dependence: ",
        M(r"TE_{s\rightarrow y} = I\left(y_{t};\, s_{t-1:t-p} \mid y_{t-1:t-p},\, c_{t-1:t-p}\right)"),
        ", where c are the other variables. IDTxl's Kraskov estimator is used with k = 4 neighbours and p = 2."),
    keep("00000028", (": for window w with past segments",
                      ": how much less effort it takes to compress the target's next segment once the source's past "
                      "is known, beyond what the target's own past gives. For window w with past segments")),
    BUL(B("PCMCI"), ": a two-stage method. The PC stage finds, for each variable, a small set of likely causes (its "
        "parents 𝒫) by repeated conditional-independence tests. The MCI (momentary conditional independence) stage "
        "then computes the partial correlation between the source at lag ℓ and the target now, after removing the "
        "linear effect of the parents of both. The value is the larger of the two lags, ",
        M(r"\max_{\ell\in\{1,2\}}\left|\rho\left(s_{t-\ell},\, y_{t} \mid \mathcal{P}(y_{t}),\, "
          r"\mathcal{P}(s_{t-\ell})\right)\right|"), "."),
    BUL(B("CCM"), ": if s drives y, the history of y carries a trace of s, so s can be reconstructed from y. The "
        "state of y at time t is described by its recent values, ",
        M(r"M_{y}(t) = \left(y_{t},\, y_{t-\delta},\, \ldots,\, y_{t-(E-1)\delta}\right)"),
        ", with E = 4 and δ = 4 samples. The E + 1 most similar states, at times ", M("t_{i}"), " outside a window "
        "of 10 samples around t, give a weighted estimate of ", M("s_{t}"), ", and the skill is the correlation "
        "between estimate and truth, ",
        M(r"\rho_{s\rightarrow y} = \mathrm{corr}\left(s_{t},\, \hat{s}_{t}\right),\quad "
          r"\hat{s}_{t} = \sum_{i=1}^{E+1} w_{i}\, s_{t_{i}},\quad w_{i} \propto e^{-d_{i}/d_{1}}"),
        ", where ", M("d_{i}"), " is the distance to the i-th closest state. A high skill for reconstructing s from y "
        "is read as s → y. The skill is averaged over realisations."),
    # ---------------------------------------------------------------- scoring
    keep("0000002D", ("Scoring:", "Scoring")),
    P("Let ", M(r"\hat{M}(g)"), " be an estimator's forward value at grid point g and ", M("L(g)"), " the truth "
      "there. Agreement is scored with Kendall's ", M(r"\tau_{b}"), " over the N grid points, which counts how often "
      "a pair of points is ordered the same way by the estimator and by the truth:"),
    EQ(r"\tau_{b} = \frac{n_{c}-n_{d}}{\sqrt{(n_{0}-n_{1})(n_{0}-n_{2})}},\qquad n_{0} = \frac{N(N-1)}{2}"),
    keep("00000030", ("the mean and standard deviation over the slices are reported. A direction error at grid point "
                      "g is a larger reverse value, and its rate is",
                      "the mean and standard deviation over the slices are reported. τ = +1 means the same order as "
                      "LKIF, 0 no relation and −1 the opposite order. Only the order counts, so estimators on "
                      "different scales can be compared.")),
    P("The true reverse flow is zero, so an estimator mistakes the direction at g when its reverse value ",
      M(r"\hat{M}_{v_{1}\rightarrow x_{2}}(g)"), " exceeds its forward value ",
      M(r"\hat{M}_{x_{2}\rightarrow v_{1}}(g)"), ". The direction-error rate is"),
    EQ(r"f = \frac{1}{N}\sum_{g=1}^{N}\mathbf{1}\left[\hat{M}_{v_{1}\rightarrow x_{2}}(g) > "
       r"\hat{M}_{x_{2}\rightarrow v_{1}}(g)\right]"),
    keep("00000033"),
    keep("00000034", (">Default<", ">Narrow<")),
    keep("0000006A"),
    keep("0000006B", ("except the sensitivity runs in Results 5.", "except the sensitivity runs in Results 6.")),
    # ---------------------------------------------------------------- results
    keep("0000006C"),
    # 1. wide grid
    keep("00000076", ("2. Wide grid", "1. Wide grid")),
    P("The first grid covers weak to strong coupling and slow to fast drivers (K from 0.4 to 2.2, μ from 0.25 to "
      "2.25). It was run twice, with a short and a long record. The figures show the long run; the short run gives "
      "similar numbers (Figure 12)."),
    P("GC orders the points best: its forward value rises with the truth and its reverse value stays at zero "
      "(Figure 1). Its τ is +0.67 in the short run and +0.64 in the long run. CCM orders the points almost as well "
      "(+0.56, +0.59), followed by PCMCI (+0.37, +0.38), TE (+0.33, +0.28) and CCC (+0.33, +0.33)."),
    keep("00000078"),
    cap("00000079", 3, 1),
    P("Figures 2 to 4 split this by parameter. Along the coupling μ every measure rises with the truth. Along the "
      "frequency ratio K, GC, TE, CCM and PCMCI rise with it, but CCC barely does (mean τ along K +0.09). Along the "
      "damping β no measure follows the truth: the normalised LKIF changes little with β, while GC, TE and CCC fall "
      "steeply. The normalisation does not explain this, because GC also disagrees with the raw flow, which rises "
      "with β while GC falls."),
    keep("0000007A"),
    cap("0000007B", 4, 2),
    keep("0000007C"),
    cap("0000007D", 5, 3),
    keep("0000007E"),
    cap("0000007F", 6, 4, ("Figures 4 to 6", "Figures 2 to 4")),
    P("CCC mistakes the direction at half of the points (50 % and 51 %), and the errors sit at slow drivers and weak "
      "coupling (Figure 5). At K = 0.4 the reverse value is the larger one at every point, and at the smallest μ at "
      "96 % to 100 % of points. The largest reverse values (+0.28 and +0.32) occur where the forward CCC is near "
      "zero. For K ≥ 1.3, CCC orders the points much better (τ = +0.51) and the forward value is larger at 73 % of "
      "points. CCM mistakes the direction at 58 % to 59 % of points, spread over the whole grid, and PCMCI at 22 % "
      "to 30 %; "
      "GC and TE never do."),
    keep("00000081"),
    cap("00000082", 7, 5),
    P("Two questions follow: whether other CCC settings remove these errors (Section 2), and how the measures "
      "compare in the region where CCC gets the direction right (Section 3)."),
    # 2. CCC settings
    keep("00000091", ("4. CCC settings and window length", "2. CCC settings and window length")),
    P("The CCC settings were first checked at one strongly coupled point (Figure 6)."),
    keep("00000092"),
    cap("00000093", 13, 6),
    keep("00000094"),
    P("A longer window does not remove the direction errors on the wide grid. The long run uses windows 3.2 times "
      "longer than the short run (past window 640 against 200 samples), yet the error pattern is unchanged "
      "(Figure 5) and τ moves only from +0.330 to +0.334. The window length changes the size and sign of CCC, not "
      "its order."),
    # 3. narrow grid
    keep("00000084", ("3. Default grid (inside the CCC box)", "3. Narrow grid (inside the CCC box)")),
    P("The second grid keeps K ≥ 1 and μ ≥ 0.5, the region where CCC got the direction right on the wide grid (the "
      "CCC box), on a finer 6 × 6 × 6 grid with 40 realisations."),
    P("Inside the box every measure agrees less with LKIF than on the wide grid, and the reason lies in the truth: "
      "the true flow ranges only from 0.41 to 0.52, against 0.03 to 0.51 on the wide grid. When all points have "
      "similar flow, small estimation errors are enough to reorder them. CCC orders the points best (τ = +0.39), "
      "followed by GC (+0.32) and CCM (+0.22); PCMCI (+0.10) and Kraskov TE (−0.05) hardly follow the truth "
      "(Figure 7)."),
    keep("00000086"),
    cap("00000087", 8, 7, ("default grid. Same layout as the wide-grid version.", "narrow grid. Same layout as Figure 1.")),
    P("The order along μ survives the narrow range: GC (+1.00), TE (+0.96), CCC (+0.87) and CCM (+0.83) follow it, "
      "PCMCI less well (+0.35) (Figures 8 to 10). Along β and K the truth hardly changes on this grid and no measure "
      "follows it, so the global τ above comes mainly from μ."),
    keep("00000088"),
    cap("00000089", 9, 8, NARROW),
    keep("0000008A"),
    cap("0000008B", 10, 9, NARROW),
    keep("0000008C"),
    cap("0000008D", 11, 10, NARROW, ("Figures 9 to 11", "Figures 8 to 10")),
    P("CCC's direction errors fall from 51 % to 16 % of points but do not disappear. They remain at the lower edge "
      "of the box: at K = 1 the reverse value is larger at 42 % of points, and at μ = 0.5 at 56 % (Figure 11). CCM "
      "still mistakes the direction at 67 % of points and PCMCI at 8 %; GC and TE never do."),
    keep("0000008F"),
    cap("00000090", 12, 11, NARROW),
    # 4. all grids
    keep("0000006D", ("1. Overview of all grids", "4. All grids compared")),
    P("Two more grids test the box. The outside-box grid lies below both CCC limits (K 0.3 to 0.9, μ 0.05 to 0.45). "
      "The stationary grid repeats the narrow grid with a damped driver (β₂ = 0.1), so the process settles to a "
      "steady state, and is scored against the LKIF at that steady state. Figure 12 collects every grid."),
    keep("0000006F"),
    cap("00000070", 1, 12),
    P("Outside the box CCC reverses the order (τ = −0.41) and its reverse value is the larger one at every point, "
      "which confirms that the box marks where CCC can be used. The same grid is easy for most other measures: "
      "bivariate GC (+0.90), CCM (+0.83) and conditional GC (+0.60) order it well, while PCMCI does not order it at "
      "all (+0.04)."),
    P("In the stationary run GC (+0.47) and TE (+0.33) agree better than on the transient narrow grid (+0.32 and "
      "−0.05). Its true flows also spread more widely (0.26 to 0.50, against 0.41 to 0.52), which alone makes "
      "ordering easier, so the gain cannot be credited to stationarity alone."),
    P("Across all grids GC and TE never mistake the direction. CCM mistakes it at 37 % to 67 % of points, CCC at "
      "16 % to 100 % and PCMCI at 4 % to 46 %. CCM therefore ranks well but cannot be used for the direction."),
    keep("00000073"),
    cap("00000074", 2, 13),
    P("Along μ almost every measure follows the truth on every grid; along β most do not (Figure 13). Against the "
      "raw (unnormalised) LKIF the ranking changes: conditional GC falls to τ = +0.20 / +0.11 on the wide grid, "
      "while bivariate GC rises to +0.51 / +0.47. Which estimator looks best therefore depends on whether the flow "
      "is normalised."),
    # 5. exact GC
    keep("00000097"),
    P("The data are an exact VAR(1) process, so GC has a closed form: the regression residual variances are "
      "replaced by the exact prediction-error variances of the model,"),
    EQ(r"F_{s\rightarrow y\mid S} = \ln\frac{\omega^{2}_{y\mid S}}{\omega^{2}_{y\mid S\cup\{s\}}}"),
    P("where ", M(r"\omega^{2}_{y\mid S}"), " is the variance of the error in predicting y from the whole past "
      "of y and the variables in S, computed exactly from Φ, Q and Σ(0) and averaged over the same time steps as "
      "the estimator. For conditional GC the denominator is the noise variance ", M("Q_{yy}"), ". The estimator uses "
      "p lags instead of the whole past, so up to sampling error it can only overstate F."),
    keep("0000009F"),
    keep("000000A0"),
    keep(
        "000000A1",
        ("about 22 times the exact GC", "about 24 times the exact GC"),
        ("from +0.13 at lag 1 to +0.51 at lag 8", "from +0.12 at lag 1 to +0.52 at lag 8"),
        ("2.8 × 10⁻¹⁴", "2.6 × 10⁻¹⁴"),
    ),
    P("The lag-2 GC used in the other sections therefore measures the size of the flow poorly but orders the points "
      "about as well as the exact GC (+0.32 against +0.35)."),
    # 6. sensitivity
    keep("000000A2"),
    P("Each sweep changes one setting on the narrow grid and keeps the others; the true flows stay between 0.40 and "
      "0.53 throughout (Figure 15). Every measure is included; CCC was computed on GPUs for the noise and "
      "sampling-interval sweeps, on the same samples as the other measures."),
    keep("000000A5"),
    keep(
        "000000A6",
        ("on the default grid", "on the narrow grid"),
        ("noise power, sampling interval and number of realisations.",
         "noise power, sampling interval (CCC windows scaled to cover the same time span) and number of "
         "realisations (CCC up to 40)."),
    ),
    P("Every measure agrees better as the noise power rises. From q = 0.01 to 1, CCC's τ rises from −0.07 to "
      "+0.65 and GC's from −0.07 to +0.62, and CCC is the highest from q = 0.1 upwards. TE (−0.44 to +0.29), CCM "
      "(−0.01 to +0.36) and PCMCI (−0.13 to +0.21) follow the same trend at lower levels. The true flows hardly "
      "change with q, so the trend lies in the estimators; its cause has not been established."),
    P("The sampling interval separates the measures. As Δt goes from 0.05 to 0.4, GC's τ rises from +0.25 to "
      "+0.62, TE's from −0.12 to +0.29 and PCMCI's from +0.01 to +0.22, while CCC stays between +0.34 and +0.39 "
      "and CCM falls from +0.28 to +0.19. For GC there is a likely reason: at a fixed lag the regression sees the "
      "past window ", M(r"\ell_{\mathrm{past}} = p\,\Delta t"), ", so a larger Δt acts like a higher lag order "
      "(Section 5). CCC's windows were scaled with Δt so that they always cover the same time span (1280 / 128 / "
      "400 samples at Δt = 0.05 down to 160 / 16 / 50 at 0.4); with windows fixed in samples CCC cannot run at "
      "Δt = 0.4, where the record has only 376 samples. CCC's direction errors stay between 15 % and 21 % in both "
      "sweeps."),
    P("GC and CCC change little beyond 10 realisations (GC +0.32 throughout, CCC +0.38 to +0.39), CCM little "
      "beyond 20, and PCMCI falls from +0.20 at R = 10 to about +0.10 from R = 20. Kraskov TE still changes at 80 "
      "(−0.13 at R = 10, −0.02 at R = 80), because its bias falls with the number of pooled samples ",
      M(r"N = R\,(T-p)"), "."),
    P("The sweep CCC values come from GPUs. A GPU rounds some float32 operations differently from a CPU, so 15 % of "
      "the per-realisation CCC values differ from a CPU run by up to 6 × 10⁻³. Averaged over realisations the "
      "difference is at most 2 × 10⁻⁴ per point, and at q = 0.1 τ and the direction errors are the same as on the "
      "CPU (+0.39, 16 %)."),
]


def blocks_by_id(body: str) -> dict[str, str]:
    """Top-level paragraphs and tables keyed by paraId."""
    out = {}
    for m in re.finditer(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", body, re.S):
        pid = re.search(r'w14:paraId="([0-9A-F]+)"', m.group(0))
        if pid:
            out[pid.group(1)] = m.group(0)
    return out


def omml_for(snippets: list[tuple[str, str]]) -> list[str]:
    """Convert (kind, latex) snippets to OMML with pandoc, in order; kind 'eq' is display, 'm' inline."""
    md = "\n\n".join(f"$${tex}$$" if kind == "eq" else f"${tex}$" for kind, tex in snippets)
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        out = Path(tmp) / "eq.docx"
        pypandoc.convert_text(md, "docx", format="markdown", outputfile=str(out))
        xml = zipfile.ZipFile(out).read("word/document.xml").decode()
    found = []
    for para in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        hit = re.search(r"<m:oMathPara>.*?</m:oMathPara>", para, re.S) or re.search(r"<m:oMath>.*?</m:oMath>", para, re.S)
        if hit:
            found.append(hit.group(0))
    if len(found) != len(snippets):
        raise RuntimeError(f"pandoc returned {len(found)} equations for {len(snippets)} snippets")
    return found


def run_props(par: str) -> list[str]:
    """The rPr of every run in a paragraph, in order."""
    return re.findall(r"<w:r [^>]*>(<w:rPr>.*?</w:rPr>)", par, re.S)


def main() -> None:
    """Rebuild the body, swap the redrawn figures and write document.xml."""
    xml = DOC.read_text()
    start, end = xml.index("<w:body>") + len("<w:body>"), xml.index("<w:sectPr")
    old = blocks_by_id(xml[start:end])

    body_ppr = "<w:pPr><w:rPr/></w:pPr>"
    body_rpr = '<w:rPr><w:rtl w:val="0"/></w:rPr>'
    bullet = old["00000007"]
    bullet_ppr = re.search(r"<w:pPr>.*?</w:pPr>", bullet, re.S).group(0)  # type: ignore[union-attr]
    bullet_bold, bullet_plain = run_props(bullet)[:2]
    caption_ppr = re.search(r"<w:pPr>.*?</w:pPr>", old["00000070"], re.S).group(0)  # type: ignore[union-attr]
    caption_rpr = run_props(old["00000070"])[0]
    eq_ppr = re.search(r"<w:pPr>.*?</w:pPr>", old["00000013"], re.S).group(0)  # type: ignore[union-attr]
    styles = {
        "body": (body_ppr, body_rpr, body_rpr.replace("<w:rtl", '<w:b w:val="1"/><w:bCs w:val="1"/><w:rtl')),
        "bullet": (bullet_ppr, bullet_plain, bullet_bold),
        "caption": (caption_ppr, caption_rpr, caption_rpr),
    }

    snippets = []
    for b in BLOCKS:
        if b[0] == "eq":
            snippets.append(("eq", b[1]))
        elif b[0] == "p":
            snippets += [("m", s[1]) for s in b[2] if isinstance(s, tuple) and s[0] == "m"]
    omml = iter(omml_for(snippets))

    def run(rpr: str, text: str) -> str:
        text = text.replace(" %", "\u00a0%")  # keep numbers and % on one line
        return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

    out = []
    used = set()
    for b in BLOCKS:
        if b[0] == "keep":
            pid, repl = b[1], b[2]
            par = old[pid]
            for o, n in repl:
                o, n = (s if s.startswith(">") else escape(s) for s in (o, n))  # ">text<" matches a whole run text
                assert par.count(o) == 1, (pid, o, par.count(o))
                par = par.replace(o, n)
            used.add(pid)
            out.append(par)
        elif b[0] == "eq":
            out.append(f"<w:p>{eq_ppr}{next(omml)}</w:p>")
        else:
            ppr, plain, bold = styles[b[1]]
            parts = []
            for s in b[2]:
                if isinstance(s, str):
                    parts.append(run(plain, s))
                elif s[0] == "b":
                    parts.append(run(bold, s[1]))
                else:
                    parts.append(next(omml))
            out.append(f"<w:p>{ppr}{''.join(parts)}</w:p>")
    assert next(omml, None) is None

    new_body = "".join(out).replace('w:fill="e6b8af"', 'w:fill="auto"')
    xml = xml[:start] + new_body + xml[end:]

    rels = (ROOT / "word" / "_rels" / "document.xml.rels").read_text()
    for pid, png in IMAGES.items():
        m = re.search(rf'<w:p [^>]*w14:paraId="{pid}"[^>]*>.*?</w:p>', xml, re.S)
        assert m is not None, pid
        rid = re.search(r'r:embed="([^"]+)"', m.group(0)).group(1)  # type: ignore[union-attr]
        target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels).group(1)  # type: ignore[union-attr]
        shutil.copyfile(png, ROOT / "word" / target)
        w, h = Image.open(png).size
        cx = int(re.search(r'<wp:extent cx="(\d+)"', m.group(0)).group(1))  # type: ignore[union-attr]
        para = re.sub(r'(<(?:wp:extent|a:ext) cx="\d+" cy=")\d+(")', rf"\g<1>{round(cx * h / w)}\g<2>", m.group(0))
        xml = xml[: m.start()] + para + xml[m.end():]
        print(f"{pid}: {target} <- {png.name}, height {cx * h / w / 914400:.2f} in")

    dropped = sorted(set(old) - used)
    print("paragraphs left out:", " ".join(dropped))
    for left in ("980000", "e6b8af", ">Default", "default grid"):
        print(f"remaining '{left}':", xml.count(left))
    DOC.write_text(xml)


if __name__ == "__main__":
    main()

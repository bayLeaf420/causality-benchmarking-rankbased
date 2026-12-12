"""Replace qualitative passages of docs/Results_Report.docx with equations (Office Math).

Edits only the paragraphs named by w14:paraId; every other byte of the document
is kept. Text runs reuse the paragraph's own run formatting, bullets keep their
bold lead run, and display equations go in new paragraphs that copy the
paragraph properties of the paragraph they follow. LaTeX is converted to OMML
with pandoc.
"""

import re
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pypandoc

DOC = Path(sys.argv[1])  # unpacked word/document.xml

# A block is ("p", [segments]) or ("eq", latex); a segment is str or ("m", latex).
M = lambda s: ("m", s)  # noqa: E731

EDITS: dict[str, list] = {
    # ---------------------------------------------------------------- Logic
    "0000000D": [
        ("p", ["The system is a damped oscillator (x₁, v₁) that a second oscillator (x₂, v₂) drives in one "
               "direction with coupling μ. With the state x = (x₁, v₁, x₂, v₂)ᵀ it is the linear SDE"]),
        ("eq", r"d\mathbf{x} = A\,\mathbf{x}\,dt + B\,d\mathbf{W},\qquad A = \begin{pmatrix} 0 & 1 & 0 & 0 \\ "
               r"-1 & -\beta & -\mu K^{2} & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & -K^{2} & -\beta_{2} \end{pmatrix},"
               r"\qquad G = BB^{\mathsf{T}} = \operatorname{diag}(0,\,q_{1},\,0,\,q_{2})"),
        ("p", ["The grid parameters are the damping β, the frequency ratio K and the coupling μ."]),
    ],
    "0000000E": [
        ("p", ["For a linear system the LKIF has a closed form in the covariance Σ(t), which follows the moment ODE"]),
        ("eq", r"\frac{d\Sigma}{dt} = A\Sigma + \Sigma A^{\mathsf{T}} + G,\qquad \Sigma(0) = "
               r"\operatorname{diag}\left(\sigma_{0}^{2}\right)"),
        ("p", ["The raw flow from component i to component j, its normalisation, and the benchmark target are"]),
        ("eq", r"T_{i\to j} = A_{ji}\,\frac{\Sigma_{ij}}{\Sigma_{jj}},\qquad \tau_{i\to j} = "
               r"\frac{\left|T_{i\to j}\right|}{\sum_{k}\left|T_{k\to j}\right| + \frac{G_{jj}}{2\Sigma_{jj}}},"
               r"\qquad \bar{\tau} = \frac{1}{t_{1}-t_{0}}\int_{t_{0}}^{t_{1}}\tau_{x_{2}\to v_{1}}(t)\,dt"),
        ("p", ["The coupling enters only through ", M(r"A_{v_{1}x_{2}} = -\mu K^{2}"),
               ". The reverse flow is the false-positive null: it is zero at every grid point, because"]),
        ("eq", r"T_{v_{1}\to x_{2}} = A_{x_{2}v_{1}}\,\frac{\Sigma_{v_{1}x_{2}}}{\Sigma_{x_{2}x_{2}}} = 0"
               r"\qquad\text{since}\qquad A_{x_{2}v_{1}} = 0"),
    ],
    "0000000F": [
        ("p", ["The data are the exact discretisation of the SDE at interval Δt, a VAR(1) process with no "
               "integration error:"]),
        ("eq", r"\mathbf{x}_{k+1} = \Phi\,\mathbf{x}_{k} + \boldsymbol{\varepsilon}_{k},\qquad \Phi = e^{A\Delta t},"
               r"\qquad \boldsymbol{\varepsilon}_{k}\sim\mathcal{N}(0,\,Q),\qquad Q = \int_{0}^{\Delta t}"
               r"e^{As}\,G\,e^{A^{\mathsf{T}}s}\,ds"),
        ("p", ["Its ensemble mean and covariance are exactly those of the truth, so data and truth describe the "
               "same process. Each grid point has R realisations from random initial conditions. The driver is "
               "undamped (β₂ = 0), so the process is not stationary, and every estimator works on the "
               "ensemble-demeaned data"]),
        ("eq", r"\tilde{\mathbf{x}}^{(r)}_{k} = \mathbf{x}^{(r)}_{k} - \frac{1}{R}\sum_{r'=1}^{R}\mathbf{x}^{(r')}_{k}"),
    ],
    # ---------------------------------------------------------------- Estimators (bullets: keep the bold lead)
    "00000014": [("bullet", [": for target y, source s and conditioning set S (all other variables; S = ∅ for "
                             "bivariate GC) at lag p = 2, ",
                             M(r"\mathrm{GC}_{s\to y\mid S} = \ln\left(\sigma^{2}_{\mathrm{red}}/\sigma^{2}_{\mathrm{full}}\right)"),
                             ", where ", M(r"\sigma^{2}_{\mathrm{full}}"), " and ", M(r"\sigma^{2}_{\mathrm{red}}"),
                             " are the least-squares residual variances of ", M("y_{t}"), " on lags "
                             "1, …, p of S ∪ {s} and of S, pooled over realisations."])],
    "00000015": [("bullet", [": ", M(r"\mathrm{TE} = \frac{1}{2}\,\mathrm{GC}"),
                             " for Gaussian processes. Its rank order is the same as GC, so it is not shown "
                             "separately."])],
    "00000016": [("bullet", [": ", M(r"\mathrm{TE}_{s\to y} = I\left(y_{t};\,s_{t-1:t-p}\mid y_{t-1:t-p},\,c_{t-1:t-p}\right)"),
                             ", estimated with IDTxl's Kraskov estimator (k = 4) at p = 2. c are the other "
                             "variables, so it is the counterpart of conditional GC."])],
    "00000017": [("bullet", [": for window w with past segments Xₚ, Yₚ and the target's present segment ΔY, ",
                             M(r"\mathrm{CCC}_{w} = \left[\mathrm{ETC}(Y_{p}\oplus\Delta Y) - \mathrm{ETC}(Y_{p})\right]"
                               r" - \left[\mathrm{ETC}(X_{p}\oplus\Delta Y,\;Y_{p}\oplus\Delta Y) - "
                               r"\mathrm{ETC}(X_{p},\,Y_{p})\right]"),
                             ", averaged over windows; ⊕ is concatenation and ETC the normalised Effort-To-Compress. "
                             "The settings are past / present / jump / bins. The JAX implementation matches the "
                             "MATLAB reference exactly."])],
    "00000018": [("bullet", [": tigramite with the partial-correlation test. The value is ",
                             M(r"\max_{\ell\in\{1,2\}}\left|\rho\left(s_{t-\ell},\,y_{t}\mid\mathcal{P}(y_{t}),\,"
                               r"\mathcal{P}(s_{t-\ell})\right)\right|"),
                             ", the momentary conditional independence (MCI) partial correlation given the parents "
                             "𝒫 chosen by the PC stage."])],
    "00000019": [("bullet", [": ",
                             M(r"\rho_{s\to y} = \operatorname{corr}\left(s_{t},\,\hat{s}_{t}\right),\quad "
                               r"\hat{s}_{t} = \sum_{i=1}^{E+1} w_{i}\,s_{t_{i}},\quad w_{i}\propto e^{-d_{i}/d_{1}}"),
                             ", where ", M("t_{i}"), " are the E + 1 nearest neighbours of ",
                             M(r"\mathbf{M}_{y}(t) = \left(y_{t},\,y_{t-\delta},\,\dots,\,y_{t-(E-1)\delta}\right)"),
                             " outside a Theiler window, with E = 4 and δ = 4 samples; averaged over "
                             "realisations."])],
    # ---------------------------------------------------------------- Scoring
    "0000001B": [
        ("p", ["The score is Kendall's ", M(r"\tau_{b}"), " between the estimator ", M(r"\hat{S}"), " and the truth ",
               M(r"\bar{\tau}"), " over the N grid points:"]),
        ("eq", r"\tau_{b} = \frac{n_{c} - n_{d}}{\sqrt{(n_{0}-n_{1})(n_{0}-n_{2})}},\qquad n_{0} = \frac{N(N-1)}{2}"),
        ("p", ["where ", M("n_{c}"), " and ", M("n_{d}"), " count the concordant and discordant pairs and ",
               M("n_{1}"), ", ", M("n_{2}"), " the pairs tied in each "
               "variable. The per-axis τ is the same statistic along one parameter with the other two fixed; the "
               "mean and standard deviation over the slices are reported. A direction error at grid point g is a "
               "larger reverse value, and its rate is"]),
        ("eq", r"f = \frac{1}{N}\sum_{g=1}^{N}\mathbb{1}\left[\hat{S}_{v_{1}\to x_{2}}(g) > \hat{S}_{x_{2}\to v_{1}}(g)\right]"),
    ],
    # ---------------------------------------------------------------- Results
    "00000057": [("p", ["Figure 1 shows ", M(r"\tau_{b}"), " (left) and the direction-error rate ", M("f"),
                        " (right) for every estimator and grid."])],
    "0000005A": [("p", ["Three patterns stand out: GC never confuses the direction and gives the best order on the "
                        "wide grids. CCC and CCM confuse the direction often; CCM ranks well but its reverse skill "
                        "is usually the larger one. All estimators agree less on the default grid, where ",
                        M(r"\bar{\tau}\in[0.411,\,0.515]"), ", against ", M(r"[0.025,\,0.511]"),
                        " on the wide grid."])],
    "0000007E": [
        ("p", ["A longer past window does not fix CCC's direction errors. The number of periods of the slowest "
               "driver in the past window is"]),
        ("eq", r"n_{\mathrm{per}} = \frac{L_{\mathrm{past}}\,\Delta t\,K_{\min}}{2\pi} = \begin{cases} 1.3, & "
               r"L_{\mathrm{past}} = 200 \\ 4.1, & L_{\mathrm{past}} = 640 \end{cases}\qquad (K_{\min} = 0.4)"),
        ("p", ["Yet the error profile does not change (Figure 7), and global τ moves only from +0.330 to +0.334. "
               "The window length changes the size and sign of CCC, not its order."]),
    ],
    "00000080": [
        ("p", ["The data model is the VAR(1) above, so GC has an exact value without regression. Let ", M("C_{S}"),
               " select the variables in a set S, and let ", M(r"\mathbf{z}_{k} = C_{S}\mathbf{x}_{k}"),
               ". The innovation variance of y given the whole past of z comes from a Kalman filter with "
               "noise-free observations, started from the initial covariance:"]),
        ("eq", r"S_{k} = C_{S}P_{k|k-1}C_{S}^{\mathsf{T}},\quad \Gamma_{k} = P_{k|k-1}C_{S}^{\mathsf{T}}S_{k}^{+},"
               r"\quad P_{k|k} = P_{k|k-1} - \Gamma_{k}C_{S}P_{k|k-1},\quad P_{k+1|k} = \Phi P_{k|k}\Phi^{\mathsf{T}}"
               r" + Q,\quad P_{0|-1} = \Sigma(0)"),
        ("p", [M(r"S_{k}"), " is the covariance of the innovation ",
               M(r"\mathbf{z}_{k} - \mathrm{E}\left[\mathbf{z}_{k}\mid\mathbf{z}_{0},\dots,\mathbf{z}_{k-1}\right]"),
               " and ", M(r"S_{k}^{+}"), " its pseudo-inverse. The filter is time-varying, so it covers the "
               "transient. With ", M(r"\omega^{2}_{k}(S) = [S_{k}]_{yy}"),
               ", the exact GC pools the same steps k = p, …, T − 1 as the estimator:"]),
        ("eq", r"F_{s\to y\mid S} = \ln\frac{\sum_{k=p}^{T-1}\omega^{2}_{k}(S)}{\sum_{k=p}^{T-1}\omega^{2}_{k}(S\cup\{s\})}"),
        ("p", ["For conditional GC, S ∪ {s} holds every variable, so ", M(r"\mathbf{z}_{k} = \mathbf{x}_{k}"),
               " and ", M(r"\omega^{2}_{k} = Q_{yy}"), " for k ≥ 1: the VAR(1) innovation is ",
               M(r"\boldsymbol{\varepsilon}_{k}"), ". The regression estimator replaces the infinite past by p "
               "lags, so its reduced residual variance can only be larger and, up to sampling error,"]),
        ("eq", r"\sigma^{2}_{\mathrm{red}}(p)\;\geq\;\frac{1}{T-p}\sum_{k=p}^{T-1}\omega^{2}_{k}(S),\qquad "
               r"\mathrm{GC}(p)\;\downarrow\;F\quad(p\to\infty)"),
    ],
    "00000083": [("p", ["The lag-2 estimate is about 22 times the exact GC (median F = 0.011 nats), and the ratio falls "
                        "slowly with the lag. Without x₂, the reduced model must rebuild it from v₂ through ",
                        M(r"x_{2}(t) = x_{2}(t_{0}) + \int_{t_{0}}^{t} v_{2}(s)\,ds"),
                        ", which needs the whole past, so a short lag overstates the information in x₂. The order "
                        "still improves with the lag, from +0.13 at lag 1 to +0.51 at lag 8, above the exact GC's "
                        "+0.35. The exact reverse GC is zero to 2.8 × 10⁻¹⁴."])],
    "00000088": [("p", ["Agreement rises with the noise power (GC from −0.17 to +0.62) and with Δt (GC from +0.24 to "
                        "+0.58). At a fixed lag the regression sees the past window ",
                        M(r"\ell_{\mathrm{past}} = p\,\Delta t"),
                        ", so a larger Δt acts like a higher lag order (Results 5). GC and CCC are converged at 10 "
                        "realisations; Kraskov TE still changes at 80, because its bias falls with the number of "
                        "pooled samples ", M(r"N = R\,(T-p)"), "."])],
    "0000008A": [
        ("p", ["Default grid, level 0.05 at every point, no correction for multiple tests. A significant forward "
               "result is a detection; a significant reverse result is a false positive. The χ² test uses the "
               "likelihood-ratio statistic of GC under the null:"]),
        ("eq", r"N\cdot\mathrm{GC}\;\sim\;\chi^{2}_{p},\qquad N = R\,(T-p)"),
        ("p", ["Trial-shuffle surrogates take the source from another realisation, ",
               M(r"s^{(r)}\to s^{((r+j)\,\mathrm{mod}\,R)},\;j = 1,\dots,J"),
               " with J = 19, which keeps each series' dynamics and breaks the coupling. The surrogate p-value "
               "and its smallest possible value are"]),
        ("eq", r"p = \frac{1 + \#\{j:\hat{S}_{j}\geq\hat{S}_{\mathrm{obs}}\}}{J+1},\qquad p_{\min} = \frac{1}{20} = 0.05"),
        ("p", ["so a surrogate test rejects when p ≤ 0.05."]),
    ],
    "0000008F": [
        ("p", ["GC and CCC are resampled over realisations with replacement (50 and 1000 replicates). Each "
               "replicate draws ", M(r"r_{1},\dots,r_{R}"), " uniformly from {1, …, R} and recomputes τ; the interval is"]),
        ("eq", r"\left[\tau^{*}_{(0.025)},\;\tau^{*}_{(0.975)}\right]"),
        ("p", ["Resampling with replacement is not valid for Kraskov TE: a duplicated realisation puts copies of "
               "samples at distance d = 0, which biases the nearest-neighbour estimate. TE therefore uses 16 "
               "random subsets of 20 of the 40 realisations, drawn without replacement."]),
    ],
}


def omml_for(snippets: list[tuple[str, str]]) -> list[str]:
    """Convert (kind, latex) snippets to OMML strings with pandoc, in order."""
    md = "\n\n".join(f"$${tex}$$" if kind == "eq" else f"${tex}$" for kind, tex in snippets)
    with tempfile.TemporaryDirectory(dir=DOC.parents[2]) as tmp:
        out = Path(tmp) / "eq.docx"
        pypandoc.convert_text(md, "docx", format="markdown", outputfile=str(out))
        xml = zipfile.ZipFile(out).read("word/document.xml").decode()
    paras = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)
    found = []
    for para in paras:
        hit = re.search(r"<m:oMathPara>.*?</m:oMathPara>", para, re.S) or re.search(r"<m:oMath>.*?</m:oMath>", para, re.S)
        if hit:
            found.append(hit.group(0))
    if len(found) != len(snippets):
        raise RuntimeError(f"pandoc returned {len(found)} equations for {len(snippets)} snippets")
    return found


def text_run(rpr: str, text: str) -> str:
    """One text run with the given run properties."""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def main() -> None:
    """Apply every edit and write document.xml back."""
    xml = DOC.read_text()
    snippets: list[tuple[str, str]] = []
    for blocks in EDITS.values():
        for kind, payload in blocks:
            if kind == "eq":
                snippets.append(("eq", payload))
            else:
                snippets += [("m", seg[1]) for seg in payload if isinstance(seg, tuple)]
    omml = iter(omml_for(snippets))

    for pid, blocks in EDITS.items():
        m = re.search(rf'(<w:p [^>]*w14:paraId="{pid}"[^>]*>)(.*?)</w:p>', xml, re.S)
        if m is None:
            raise KeyError(pid)
        open_tag, inner = m.group(1), m.group(2)
        ppr_m = re.search(r"<w:pPr>.*?</w:pPr>", inner, re.S)
        ppr = ppr_m.group(0) if ppr_m else ""
        runs = re.findall(r"<w:r[ >].*?</w:r>", inner, re.S)
        rpr_of = lambda run: (re.search(r"<w:rPr>.*?</w:rPr>", run, re.S) or [""])[0]  # noqa: E731
        out_paras = []
        for b, (kind, payload) in enumerate(blocks):
            if kind == "eq":
                out_paras.append(f"<w:p>{ppr}{next(omml)}</w:p>")
                continue
            lead, rpr = "", rpr_of(runs[0])
            if kind == "bullet":
                lead, rpr = runs[0], rpr_of(runs[1])
            body = "".join(next(omml) if isinstance(seg, tuple) else text_run(rpr, seg) for seg in payload)
            tag = open_tag if b == 0 else "<w:p>"
            out_paras.append(f"{tag}{ppr}{lead}{body}</w:p>")
        xml = xml[: m.start()] + "".join(out_paras) + xml[m.end():]
        print(f"edited {pid}: {len(blocks)} block(s)")
    DOC.write_text(xml)


if __name__ == "__main__":
    main()

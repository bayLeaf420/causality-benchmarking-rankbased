"""Add the PCMCI and CCM significance tests and the CCM interval to docs/Results_Report.docx.

Edits by w14:paraId in an unpacked document.xml: text replacements inside one
run, new paragraphs (with Office Math via pandoc) after an anchor paragraph that
copy its paragraph and run formatting, and figure swaps that keep the width and
set the height from the new image's aspect ratio. Everything else is unchanged.

    python claude_tests/report_add_significance.py docs/_edit/unpacked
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

ROOT = Path(sys.argv[1])  # unpacked docx
DOC = ROOT / "word" / "document.xml"
FIGS = Path("docs/figures")
M = lambda s: ("m", s)  # noqa: E731

# (paraId, old text, new text) inside one run
REPLACE = [
    (
        "00000008",
        "so it does not give the direction.",
        "so it does not give the direction. PCMCI's test keeps the 5 % false-positive level once corrected for its "
        "two lags; CCM's tests find dependence in both directions.",
    ),
    (
        "0000008C",
        "Default grid; the TE test covers a 3 × 3 × 3 sub-grid.",
        "Default grid; the TE test covers a 3 × 3 × 3 sub-grid. PCMCI p-values are Bonferroni-corrected for its two "
        "lags.",
    ),
    (
        "0000008F",
        "GC and CCC are resampled over realisations with replacement (50 and 1000 replicates). ",
        "GC, CCC and CCM are resampled over realisations with replacement (50, 1000 and 1000 replicates; CCC and CCM "
        "resample their stored per-realisation values). ",
    ),
]

# paraId -> blocks inserted after it: ("p", [segments]) or ("eq", latex)
AFTER = {
    "0000008D": [
        ("p", ["PCMCI gives an analytic p-value for each lag, and the stored value is their minimum. Under the null "
               "the minimum of two p-values falls below α too often, so the test rejects only when the corrected value "
               "is below α:"]),
        ("eq", r"P\left(\min(p_{1},p_{2})\leq\alpha\right)\approx 1-(1-\alpha)^{2} = 0.0975,\qquad "
               r"\text{reject when}\quad 2\,\min(p_{1},p_{2})\leq\alpha"),
        ("p", ["The corrected false-positive rate is 5.1 % on the default grid (11.1 % uncorrected) and 4.8 % to 8.0 % "
               "on the other grids. PCMCI detects the link at 78 % of default-grid points, 80 % on the stationary grid "
               "and 42 % to 48 % on the wide grids. Outside the CCC box it detects 7.9 %, close to its 5.1 % "
               "false-positive rate there."]),
        ("p", ["CCM skill is high in both directions (", M(r"\rho\geq 0.83"),
               " at every point), so a test against zero says nothing. CCM uses the trial-shuffle surrogates of GC, "
               "and a paired t-test on the per-realisation difference"]),
        ("eq", r"d_{r} = \rho^{(r)}_{x_{2}\to v_{1}} - \rho^{(r)}_{v_{1}\to x_{2}},\qquad "
               r"t = \frac{\bar{d}}{s_{d}/\sqrt{R}}\;\sim\;t_{R-1}"),
        ("p", ["The surrogates are significant at every point in both directions: shuffling breaks the shared "
               "dynamics, and every surrogate skill (0.47 to 0.81) is below every observed skill. The surrogate test "
               "therefore finds dependence, not its direction. The paired test favours the reverse direction at 64 % "
               "of points and the forward direction at 28 %, as the direction errors in Figure 1 suggest."]),
    ],
    "00000092": [
        ("p", ["CCM's intervals are wider than those of GC and CCC. The bootstrap τ is also biased towards zero. A "
               "replicate holds on average the fraction"]),
        ("eq", r"\frac{\mathrm{E}\left[n_{\mathrm{distinct}}\right]}{R} = 1-\left(1-\frac{1}{R}\right)^{R}"
               r"\approx 0.64\qquad (R = 40)"),
        ("p", ["of the realisations, so its means are noisier than the full-sample mean. Along μ the CCM point "
               "(+0.87) therefore lies above its interval [+0.74, +0.84], and the CCC point lies at the upper end of "
               "its interval."]),
    ],
}

# paraId of the figure paragraph -> new image
IMAGES = {"0000008B": FIGS / "significance.png", "00000090": FIGS / "confidence.png"}


def omml_for(snippets: list[tuple[str, str]]) -> list[str]:
    """Convert (kind, latex) snippets to OMML strings with pandoc, in order."""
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


def paragraph(xml: str, pid: str) -> re.Match[str]:
    """The paragraph with this paraId."""
    m = re.search(rf'<w:p [^>]*w14:paraId="{pid}"[^>]*>.*?</w:p>', xml, re.S)
    if m is None:
        raise KeyError(pid)
    return m


def main() -> None:
    """Apply text replacements, insertions and image swaps."""
    xml = DOC.read_text()
    for pid, old, new in REPLACE:
        m = paragraph(xml, pid)
        assert m.group(0).count(escape(old)) == 1, (pid, old)
        xml = xml[: m.start()] + m.group(0).replace(escape(old), escape(new)) + xml[m.end():]

    snippets = [("eq", b[1]) if b[0] == "eq" else ("m", s[1]) for bl in AFTER.values() for b in bl
                for s in ([None] if b[0] == "eq" else [s for s in b[1] if isinstance(s, tuple)])]
    omml = iter(omml_for(snippets))
    for pid, blocks in AFTER.items():
        m = paragraph(xml, pid)
        ppr = re.search(r"<w:pPr>.*?</w:pPr>", m.group(0), re.S).group(0)  # type: ignore[union-attr]
        rpr = re.search(r"<w:r[ >].*?(<w:rPr>.*?</w:rPr>)", m.group(0), re.S).group(1)  # type: ignore[union-attr]
        new = []
        for kind, payload in blocks:
            if kind == "eq":
                new.append(f"<w:p>{ppr}{next(omml)}</w:p>")
            else:
                body = "".join(next(omml) if isinstance(s, tuple) else
                               f'<w:r>{rpr}<w:t xml:space="preserve">{escape(s)}</w:t></w:r>' for s in payload)
                new.append(f"<w:p>{ppr}{body}</w:p>")
        xml = xml[: m.end()] + "".join(new) + xml[m.end():]

    rels = (ROOT / "word" / "_rels" / "document.xml.rels").read_text()
    for pid, png in IMAGES.items():
        m = paragraph(xml, pid)
        rid = re.search(r'r:embed="([^"]+)"', m.group(0)).group(1)  # type: ignore[union-attr]
        target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels).group(1)  # type: ignore[union-attr]
        shutil.copyfile(png, ROOT / "word" / target)
        w, h = Image.open(png).size
        cx = int(re.search(r'<wp:extent cx="(\d+)"', m.group(0)).group(1))  # type: ignore[union-attr]
        cy = round(cx * h / w)
        para = re.sub(r'(<(?:wp:extent|a:ext) cx="\d+" cy=")\d+(")', rf"\g<1>{cy}\g<2>", m.group(0))
        xml = xml[: m.start()] + para + xml[m.end():]
        print(f"{pid}: {target} <- {png.name}, height {cy / 914400:.2f} in")
    DOC.write_text(xml)
    print("done")


if __name__ == "__main__":
    main()

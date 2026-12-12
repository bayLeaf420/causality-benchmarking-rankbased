"""Add the PCMCI confidence interval to docs/Results_Report.docx: new Figure 17 and two sentences in Section 8.

Text is replaced inside single runs (each old string must occur once in the
document); the figure keeps its width and takes its height from the new image.

    python claude_tests/report_add_pcmci_ci.py docs/_edit/unpacked
"""

import re
import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

ROOT = Path(sys.argv[1])
DOC = ROOT / "word" / "document.xml"

REPLACE = [
    (
        "GC, CCC and CCM are resampled over realisations with replacement (50, 1000 and 1000 replicates; CCC and CCM "
        "resample their stored per-realisation values). ",
        "GC, CCC, PCMCI and CCM are resampled over realisations with replacement (50, 1000, 50 and 1000 replicates; "
        "CCC and CCM resample their stored per-realisation values, GC and PCMCI are rerun on each replicate). ",
    ),
    (
        "CCM's intervals are wider than those of GC and CCC. ",
        "PCMCI's and CCM's intervals are wider than those of GC and CCC: PCMCI's global τ is +0.13 [+0.08, +0.17], "
        "and along β its interval spans [+0.01, +0.20]. ",
    ),
]
FIGURE_PARA, PNG = "00000090", Path("docs/figures/confidence.png")


def main() -> None:
    """Apply the replacements and swap the figure."""
    xml = DOC.read_text()
    for old, new in REPLACE:
        assert xml.count(escape(old)) == 1, old
        xml = xml.replace(escape(old), escape(new))
    m = re.search(rf'<w:p [^>]*w14:paraId="{FIGURE_PARA}"[^>]*>.*?</w:p>', xml, re.S)
    assert m is not None
    rels = (ROOT / "word" / "_rels" / "document.xml.rels").read_text()
    rid = re.search(r'r:embed="([^"]+)"', m.group(0)).group(1)  # type: ignore[union-attr]
    target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels).group(1)  # type: ignore[union-attr]
    shutil.copyfile(PNG, ROOT / "word" / target)
    w, h = Image.open(PNG).size
    cx = int(re.search(r'<wp:extent cx="(\d+)"', m.group(0)).group(1))  # type: ignore[union-attr]
    para = re.sub(r'(<(?:wp:extent|a:ext) cx="\d+" cy=")\d+(")', rf"\g<1>{round(cx * h / w)}\g<2>", m.group(0))
    DOC.write_text(xml[: m.start()] + para + xml[m.end():])
    print(f"{target} <- {PNG.name}, height {cx * h / w / 914400:.2f} in")


if __name__ == "__main__":
    main()

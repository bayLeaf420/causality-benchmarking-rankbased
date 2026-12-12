"""List the reviewer feedback in docs/Results_Report.docx: red-font comments and red-highlighted text.

Each paragraph is printed with its paraId; red-font runs are wrapped in [[RED: ...]],
red-highlighted or red-shaded runs in {{HL: ...}}, equations shown as <eq>. Only
paragraphs that contain feedback, plus the paragraph before each, are printed.

    python claude_tests/report_feedback_extract.py docs/Results_Report.docx
"""

import re
import sys
import zipfile

xml = zipfile.ZipFile(sys.argv[1]).read("word/document.xml").decode()
RED = re.compile(r'<w:color w:val="(FF0000|ff0000|E06666|CC0000|C00000|EA4335|FF0000)"', re.I)


def is_red(rpr: str) -> bool:
    """True if the run colour is reddish (high red, low green and blue)."""
    m = re.search(r'<w:color w:val="([0-9A-Fa-f]{6})"', rpr)
    if not m:
        return False
    r, g, b = (int(m.group(1)[i : i + 2], 16) for i in (0, 2, 4))
    return r > 150 and g < 110 and b < 110


def is_hl(rpr: str) -> bool:
    """True if the run is highlighted or shaded red."""
    if re.search(r'<w:highlight w:val="(red|darkRed)"', rpr):
        return True
    m = re.search(r'<w:shd [^>]*w:fill="([0-9A-Fa-f]{6})"', rpr)
    if m:
        r, g, b = (int(m.group(1)[i : i + 2], 16) for i in (0, 2, 4))
        return r > 200 and r - g > 30 and r - b > 30  # e.g. Google Docs "light red berry" e6b8af
    return False


paras = re.findall(r"(<w:p [^>]*?>|<w:p>)(.*?)</w:p>", xml, re.S)
rows = []
for open_tag, body in paras:
    pid = re.search(r'w14:paraId="([0-9A-F]+)"', open_tag)
    out, flag = [], False
    for tok in re.finditer(r"<w:r[ >].*?</w:r>|<m:oMath(?:Para)?>.*?</m:oMath(?:Para)?>", body, re.S):
        t = tok.group(0)
        if t.startswith("<m:"):
            out.append("<eq>")
            continue
        rpr = (re.search(r"<w:rPr>.*?</w:rPr>", t, re.S) or [""])[0] if re.search(r"<w:rPr>", t) else ""
        text = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", t, re.S))
        if not text:
            continue
        if is_red(rpr):
            out.append(f"[[RED: {text}]]")
            flag = True
        elif is_hl(rpr):
            out.append(f"{{{{HL: {text}}}}}")
            flag = True
        else:
            out.append(text)
    rows.append((pid.group(1) if pid else "-", "".join(out), flag))

shown = set()
for i, (pid, text, flag) in enumerate(rows):
    if flag:
        for j in (i - 1, i):
            if j >= 0 and j not in shown:
                shown.add(j)
                print(f"--- {rows[j][0]}{' (feedback)' if rows[j][2] else ''}\n{rows[j][1]}\n")

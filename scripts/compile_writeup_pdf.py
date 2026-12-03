r"""Compile `runs/writeup_v2/RESEARCH_WRITEUP_CLEAN.md` into a Nature Communications–style camera-ready PDF (`<= 10 pages, <= 10 MB`).

Features:
  - Editorial journal typography: Charter serif body + Avenir Next / Helvetica Neue sans headings, captions & tables
  - True balanced 2-column body blocks separated by full-width figures and Nature-style Booktabs tables
  - Multi-tier Booktabs spanner headers (\cmidrule gaps), section sub-headers, muted inline 95% CIs, Fig.-matched color dots, and table footnotes below bottom rules
  - Generous A4 print margins (19mm/17mm), running headers & page numbers, Nature-style masthead & Abstract card
  - Zero raw LaTeX leaks, zero em dashes, zero cluttered gray code pills, strict page-break hygiene
"""
from __future__ import annotations

import base64
import html
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W2 = ROOT / "runs" / "writeup_v2"
MD_PATH = W2 / "RESEARCH_WRITEUP_CLEAN.md"
HTML_PATH = W2 / "writeup_print.html"
PDF_PATH = W2 / "Zindi_Vessel_Noise_Research_WriteUp.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def format_inline(text: str, in_table: bool = False) -> str:
    codes = []

    def _save_code(m):
        raw = m.group(1)
        esc = html.escape(raw)
        if not in_table and len(raw) >= 18:
            esc = esc.replace("/", "/<wbr>").replace("_", "_<wbr>")
        codes.append(f"<code>{esc}</code>")
        return f"@@CODE{len(codes)-1}@@"

    text = re.sub(r"`([^`]+)`", _save_code, text)

    def _conv_math(m):
        s = m.group(1)
        rep = [
            (r"X \in \mathbb{R}^{15 \times 25}", "<i>X</i> &isin; &#8477;<sup>15&times;25</sup>"),
            (r"w_{m,b} = 10^{X_{m,b}/10} / \sum_{(m',b') \in \Omega} 10^{X_{m',b'}/10}",
             "<i>w<sub>m,b</sub></i> = 10<sup><i>X<sub>m,b</sub></i>/10</sup> / &Sigma;<sub>(<i>m</i>',<i>b</i>')&isin;&Omega;</sub> 10<sup><i>X<sub>m',b'</sub></i>/10</sup>"),
            (r"\hat{\alpha} = Q_{0.08}\!\big(w_{m,b}/u_{m,b}\big)",
             "&alpha;&#770; = <i>Q</i><sub>0.08</sub>(<i>w<sub>m,b</sub></i> / <i>u<sub>m,b</sub></i>)"),
            (r"\hat{y} = \sum_{m,b} p^{\text{ves}}_{m,b}\,w_{m,b}",
             "<i>y</i>&#770; = &Sigma;<sub><i>m,b</i></sub> <i>p</i><sup>ves</sup><sub><i>m,b</i></sub> <i>w<sub>m,b</sub></i>"),
            (r"E_{\text{msfd,ex10}}(w) = \max\!\big(\overline{L}_{63\text{–}126}(w) - Q_{0.10,\text{rec}}(\overline{L}_{63\text{–}126}),\, 0\big)",
             "<i>E</i><sub>msfd,ex10</sub>(<i>w</i>) = max(<i>L</i>&#772;<sub>63&ndash;126</sub>(<i>w</i>) &minus; <i>Q</i><sub>0.10,rec</sub>(<i>L</i>&#772;<sub>63&ndash;126</sub>), 0)"),
            (r"E_{\text{msfd,ex10}} - E_{\text{hf,ex10}}",
             "<i>E</i><sub>msfd,ex10</sub> &minus; <i>E</i><sub>hf,ex10</sub>"),
            (r"E_{\text{msfd,ex10}}", "<i>E</i><sub>msfd,ex10</sub>"),
            (r"E_{\text{hf,ex10}}", "<i>E</i><sub>hf,ex10</sub>"),
            (r"A_{\text{vtuad}}", "<i>A</i><sub>vtuad</sub>"),
            (r"S_{\text{HF}}", "<i>S</i><sub>HF</sub>"),
            (r"\text{PI}_{95}", "PI<sub>95</sub>"),
            (r"0.5 \cdot [f(X) + f(X_{\text{rev}})]",
             "0.5 &middot; [<i>f</i>(<i>X</i>) + <i>f</i>(<i>X</i><sub>rev</sub>)]"),
            (r"\sigma_{\text{BG}} = 0.27\text{ dB}", "&sigma;<sub>BG</sub> = 0.27 dB"),
            (r"\mathcal{N}(3.0, 7.5^2)", "<i>N</i>(3.0, 7.5<sup>2</sup>)"),
            (r"\log_{10}(f)", "log<sub>10</sub>(<i>f</i>)"),
            (r"\hat{\sigma}_{\text{BG}}", "&sigma;&#770;<sub>BG</sub>"),
            (r"\sigma_{\text{BG}}", "&sigma;<sub>BG</sub>"),
            (r"\hat{\sigma}_{m,b}", "&sigma;&#770;<sub><i>m,b</i></sub>"),
            (r"\hat{\sigma}", "&sigma;&#770;"),
            (r"\hat{B}", "<i>B</i>&#770;"),
            (r"\hat{y}", "<i>y</i>&#770;"),
            (r"E^{\text{bg}}", "<i>E</i><sup>bg</sup>"),
            (r"E_{\text{bg}}", "<i>E</i><sub>bg</sub>"),
            (r"E_{\text{obs}}", "<i>E</i><sub>obs</sub>"),
            (r"B_{\text{raw}}", "<i>B</i><sub>raw</sub>"),
            (r"u_{m,b}", "<i>u<sub>m,b</sub></i>"),
            (r"w_{m,b}", "<i>w<sub>m,b</sub></i>"),
            (r"X_{m,b}", "<i>X<sub>m,b</sub></i>"),
            (r"\text{softplus}", "softplus"),
            (r"\le", "&le;"),
            (r"\ge", "&ge;"),
            (r"\times", "&times;"),
            (r"\pm", "&plusmn;"),
            (r"\sigma", "&sigma;"),
        ]
        for k, v in rep:
            s = s.replace(k, v)
        assert "\\" not in s, f"Unconverted LaTeX token in math: {s}"
        cls = "tmath" if in_table else "math"
        return f"<span class='{cls}'>{s}</span>"

    text = re.sub(r"\$([^$]+)\$", _conv_math, text)
    text = text.replace(r"\*", "*")
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    for idx, c in enumerate(codes):
        text = text.replace(f"@@CODE{idx}@@", c)
    return text


def format_nature_caption(raw_line: str) -> str:
    """Formats '*Fig. 1 | Bold title.* Rest of caption.' in exact Nature style."""
    s = raw_line.strip()
    m = re.match(r"^\*([^*]+)\*\s*(.*)$", s)
    if m:
        lead = format_inline(m.group(1))
        rest = format_inline(m.group(2))
        if rest:
            return f"<span class='cap-lead'>{lead}</span> {rest}"
        return f"<span class='cap-lead'>{lead}</span>"
    return format_inline(s)


def _style_ci(cell_html: str) -> str:
    """Renders inline '[lo, hi]' intervals in refined muted slate so point estimates pop."""
    return re.sub(r"(\[[0-9.,\s]+\]\*?)", r"<span class='ci'>\1</span>", cell_html)


def render_nature_table(tbl_idx: int, headers: list[str], aligns: list[str], body_rows: list[list[str]], cap_html: str, note_html: str) -> str:
    """Renders Tables 1, 2, and 3 in true Nature Communications Booktabs style with spanners, group dividers, and footnotes."""
    ncols = len(headers)

    # --- Table 1: Clean-Room Ablation Ladder ---
    if tbl_idx == 1:
        colgroup = (
            "<colgroup>"
            "<col style='width:5%'/>"
            "<col style='width:42%'/>"
            "<col style='width:6.5%'/>"
            "<col style='width:7%'/>"
            "<col style='width:8.5%'/>"
            "<col style='width:7%'/>"
            "<col style='width:8%'/>"
            "<col style='width:9%'/>"
            "<col style='width:7%'/>"
            "</colgroup>"
        )
        thead = (
            "<thead>"
            "<tr class='spanner'>"
            "<th colspan='4'></th>"
            "<th colspan='3'><span class='cmid'>Unseen Validation (0% Test.csv)</span></th>"
            "<th colspan='2'><span class='cmid'>Live Public LB</span></th>"
            "</tr>"
            "<tr class='cols-hd'>"
            "<th style='text-align:left'>Stage</th>"
            "<th style='text-align:left'>Model / Ensemble</th>"
            "<th style='text-align:right'>Sites</th>"
            "<th style='text-align:right'>Params</th>"
            "<th style='text-align:right'>clean_vs</th>"
            "<th style='text-align:right'>AUC</th>"
            "<th style='text-align:right'>Hulls</th>"
            "<th style='text-align:right'>1&minus;RMSE</th>"
            "<th style='text-align:right'>AUC</th>"
            "</tr>"
            "</thead>"
        )
        group_before = {
            "B0": "Baselines",
            "C1": "Single-Family Clean-Room Neural Models",
            "C5": "Multi-Family Ensembles &amp; Controlled Negative Ablations",
        }
        highlight_stages = {"C7": "row-win", "C10": "row-win-alt"}
        out = [colgroup, thead, "<tbody>"]
        for cells in body_rows:
            stage_plain = re.sub(r"[*`]", "", cells[0]).strip()
            if stage_plain in group_before:
                out.append(f"<tr class='grp'><td colspan='{ncols}'>{group_before[stage_plain]}</td></tr>")
            rcls = highlight_stages.get(stage_plain, "")
            tds = []
            for ci, (c, a) in enumerate(zip(cells, aligns)):
                h = format_inline(c, in_table=True)
                cls = " class='num'" if ci >= 2 else (" class='stage'" if ci == 0 else "")
                tds.append(f"<td{cls} style='text-align:{a}'>{h}</td>")
            out.append(f"<tr class='{rcls}'>" + "".join(tds) + "</tr>")
        out.append("</tbody>")
        tcls = "tbl-t1"

    # --- Table 2: Ten-Station South African Atlas ---
    elif tbl_idx == 2:
        colgroup = (
            "<colgroup>"
            "<col style='width:2.8%'/>"
            "<col style='width:13.4%'/>"
            "<col style='width:15.3%'/>"
            "<col style='width:6.5%'/>"
            "<col style='width:4.8%'/>"
            "<col style='width:5.2%'/>"
            "<col style='width:15.5%'/>"
            "<col style='width:6.0%'/>"
            "<col style='width:14.5%'/>"
            "<col style='width:5.2%'/>"
            "<col style='width:10.8%'/>"
            "</colgroup>"
        )
        thead = (
            "<thead>"
            "<tr class='spanner'>"
            "<th colspan='3'></th>"
            "<th colspan='3'><span class='cmid'>Archive Coverage</span></th>"
            "<th colspan='2'><span class='cmid'>Shipping Corridor (dB)</span></th>"
            "<th colspan='3'><span class='cmid'>Transient &amp; SABG Uncertainty</span></th>"
            "</tr>"
            "<tr class='cols-hd'>"
            "<th style='text-align:right'>#</th>"
            "<th style='text-align:left'>Station</th>"
            "<th style='text-align:left'>Functional Role</th>"
            "<th style='text-align:right'>QC Win</th>"
            "<th style='text-align:right'>Days</th>"
            "<th style='text-align:right'>Raw</th>"
            "<th style='text-align:right'><i>E</i><sub>msfd,ex10</sub> [95% CI]</th>"
            "<th style='text-align:right'>LF&minus;HF</th>"
            "<th style='text-align:right'><i>A</i><sub>vtuad</sub> [95% CI]</th>"
            "<th style='text-align:right'>&sigma;<sub>BG</sub></th>"
            "<th style='text-align:right'>PI<sub>95</sub> [lo, hi]</th>"
            "</tr>"
            "</thead>"
        )
        dot_map = {
            "Richards Bay": "dot-port",
            "Durban": "dot-port",
            "Sea Point": "dot-port",
            "Saldanha Bay": "dot-port",
            "Bird Island*": "dot-flow",
            "Cape St Francis": "dot-corr",
            "Cape Recife": "dot-corr",
            "Fish Hoek": "dot-corr",
            "Riy Banks": "dot-mpa",
            "St Croix Island": "dot-mpa",
        }
        out = [colgroup, thead, "<tbody>"]
        for cells in body_rows:
            st_plain = re.sub(r"[*`\\]", "", cells[1]).strip()
            st_key = "Bird Island*" if "Bird Island" in st_plain else st_plain
            rcls = "row-flag" if "Bird Island" in st_plain else ("row-mpa" if "St Croix" in st_plain else "")
            tds = []
            for ci, (c, a) in enumerate(zip(cells, aligns)):
                h = format_inline(c, in_table=True)
                if ci == 1:
                    dcls = dot_map.get(st_key, "dot-corr")
                    h = f"<span class='dot {dcls}'></span>{h}"
                    tds.append(f"<td class='nowrap' style='text-align:left'>{h}</td>")
                elif ci in (6, 8):
                    h = _style_ci(h)
                    tds.append(f"<td class='num' style='text-align:{a}'>{h}</td>")
                elif ci == 10:
                    tds.append(f"<td class='num ci-col' style='text-align:{a}'>{h}</td>")
                elif ci == 2:
                    tds.append(f"<td class='role' style='text-align:left'>{h}</td>")
                else:
                    cls = " class='num'" if ci != 2 else ""
                    tds.append(f"<td{cls} style='text-align:{a}'>{h}</td>")
            out.append(f"<tr class='{rcls}'>" + "".join(tds) + "</tr>")
        out.append("</tbody>")
        tcls = "tbl-t2"

    # --- Table 3: Cross-Simulator Generalization Matrix ---
    elif tbl_idx == 3:
        colgroup = (
            "<colgroup>"
            "<col style='width:15.5%'/>"
            "<col style='width:22.5%'/>"
            "<col style='width:6.5%'/>"
            "<col style='width:19.5%'/>"
            "<col style='width:9.0%'/>"
            "<col style='width:9.0%'/>"
            "<col style='width:9.0%'/>"
            "<col style='width:9.0%'/>"
            "</colgroup>"
        )
        thead = (
            "<thead>"
            "<tr class='spanner'>"
            "<th colspan='4'></th>"
            "<th colspan='4'><span class='cmid'>Unseen-Station Benchmark (1&minus;RMSE, 0% Test.csv)</span></th>"
            "</tr>"
            "<tr class='cols-hd'>"
            "<th style='text-align:left'>Model / Ensemble</th>"
            "<th style='text-align:left'>Architecture</th>"
            "<th style='text-align:right'>Params</th>"
            "<th style='text-align:left'>Training Regime</th>"
            "<th style='text-align:right'>clean_vs<br><span class='th-sub'>(n = 2,048)</span></th>"
            "<th style='text-align:right'>stat_vs<br><span class='th-sub'>(n = 2,048)</span></th>"
            "<th style='text-align:right'>dr_vs<br><span class='th-sub'>(n = 1,536)</span></th>"
            "<th style='text-align:right'>3-Reg<br><span class='th-sub'>Mean</span></th>"
            "</tr>"
            "</thead>"
        )
        group_before = {
            "v20_wide49_val": "Strictly Unseen 5-Site Clean-Room Models (0% Station Overlap with vs)",
            "v22_unet53_all": "10-Site 2D-RoPE Attention Models (Capped at 30% Weight in C10)",
            "C7 (qtD5XYKe)": "Multi-Family Clean-Room Ensembles",
        }
        out = [colgroup, thead, "<tbody>"]
        for cells in body_rows:
            m_plain = re.sub(r"[*`]", "", cells[0]).strip()
            if m_plain in group_before:
                out.append(f"<tr class='grp'><td colspan='{ncols}'>{group_before[m_plain]}</td></tr>")
            rcls = "row-win-alt" if m_plain.startswith("C10") else ("row-win" if m_plain.startswith("C7") else "")
            tds = []
            for ci, (c, a) in enumerate(zip(cells, aligns)):
                h = format_inline(c, in_table=True)
                cls = " class='num'" if ci in (2, 4, 5, 6, 7) else (" class='nowrap'" if ci == 0 else "")
                tds.append(f"<td{cls} style='text-align:{a}'>{h}</td>")
            out.append(f"<tr class='{rcls}'>" + "".join(tds) + "</tr>")
        out.append("</tbody>")
        tcls = "tbl-t3"

    else:
        rows_html = ["<thead><tr class='cols-hd'>" + "".join(f"<th style='text-align:{a}'>{format_inline(h, in_table=True)}</th>" for h, a in zip(headers, aligns)) + "</tr></thead><tbody>"]
        for cells in body_rows:
            rows_html.append("<tr>" + "".join(f"<td style='text-align:{a}'>{format_inline(c, in_table=True)}</td>" for c, a in zip(cells, aligns)) + "</tr>")
        rows_html.append("</tbody>")
        out = rows_html
        tcls = ""

    fn_block = f"<div class='tfn'>{note_html}</div>" if note_html else ""
    return f"<div class='tbl-wrap'>{cap_html}<table class='{tcls}'>{''.join(out)}</table>{fn_block}</div>"


def build_sections(md_text: str) -> str:
    lines = md_text.splitlines()
    title_html = ""
    meta_html = ""
    term_html = ""
    abstract_paras = []
    blocks = []  # list of (kind, html) where kind in ('flow', 'full')
    tbl_counter = 0

    in_abstract = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("# ") and not title_html:
            title_html = format_inline(s[2:])
            i += 1
            continue
        if s.startswith("**Author:**") and not meta_html:
            meta_html = format_inline(s)
            i += 1
            continue
        if s.startswith("**Terminology Note:**") and not term_html:
            term_html = format_inline(s)
            i += 1
            continue
        if s == "## Abstract":
            in_abstract = True
            i += 1
            continue
        if in_abstract:
            if s.startswith("## "):
                in_abstract = False
                continue
            p_lines = [s]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", "---")):
                p_lines.append(lines[i].strip())
                i += 1
            abstract_paras.append(f"<p>{format_inline(' '.join(p_lines))}</p>")
            continue

        if s.startswith("## "):
            blocks.append(("flow", f"<h2>{format_inline(s[3:])}</h2>"))
            i += 1
            continue
        if s.startswith("### "):
            blocks.append(("flow", f"<h3>{format_inline(s[4:])}</h3>"))
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$"):
            eq_html = (
                "<div class='eq-wrap'>"
                "<div class='eq'>"
                "<i>y</i> = "
                "&Sigma;<sub>(<i>m</i>,<i>b</i>)&isin;&Omega;</sub> <i>E</i><sup>add,vessel</sup><sub><i>m</i>,<i>b</i></sub>"
                " &frasl; "
                "&Sigma;<sub>(<i>m</i>,<i>b</i>)&isin;&Omega;</sub> "
                "(<i>E</i><sup>bg</sup><sub><i>m</i>,<i>b</i></sub> + <i>E</i><sup>add,vessel</sup><sub><i>m</i>,<i>b</i></sub> + <i>E</i><sup>add,ambient</sup><sub><i>m</i>,<i>b</i></sub>),"
                "&emsp;&emsp;"
                "Score = 1 &minus; &radic;<span class='rad'>(1/<i>N</i>) &Sigma;<sub><i>i</i>=1</sub><sup><i>N</i></sup> (<i>y</i>&#770;<sub><i>i</i></sub> &minus; <i>y</i><sub><i>i</i></sub>)<sup>2</sup></span>"
                "</div><div class='eq-num'>(1)</div></div>"
            )
            blocks.append(("full", eq_html))
            i += 1
            continue
        if s.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                img_p = W2 / m.group(2)
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                cap = ""
                if i + 1 < len(lines) and lines[i + 1].strip().startswith("*Fig."):
                    cap = format_nature_caption(lines[i + 1].strip())
                    i += 1
                blocks.append(("full", f"<figure class='fig'><img src='data:image/png;base64,{b64}'/><figcaption class='cap'>{cap}</figcaption></figure>"))
                i += 1
                continue
        if s.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            blocks.append(("full", "<pre class='codeblock'><code>" + "\n".join(code_lines) + "</code></pre>"))
            i += 1
            continue
        if s.startswith("|"):
            tbl_counter += 1
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            cap = ""
            note = ""
            if j < len(lines) and lines[j].strip().startswith("*Table"):
                cap = f"<div class='tcap'>{format_nature_caption(lines[j].strip())}</div>"
                j += 1
                if j < len(lines) and lines[j].strip().startswith("*Note:*"):
                    note = format_inline(lines[j].strip())
                    j += 1
                i = j
            headers = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            aligns = []
            for c in tbl_lines[1].strip("|").split("|"):
                c = c.strip()
                aligns.append("right" if c.endswith(":") and not c.startswith(":") else ("center" if c.startswith(":") and c.endswith(":") else "left"))
            body_rows = [[c.strip() for c in rln.strip("|").split("|")] for rln in tbl_lines[2:]]
            blocks.append(("full", render_nature_table(tbl_counter, headers, aligns, body_rows, cap, note)))
            continue
        if re.match(r"^(\d+\.|-)\s+", s):
            is_ol = bool(re.match(r"^\d+\.\s+", s))
            tag = "ol" if is_ol else "ul"
            items = []
            while i < len(lines) and re.match(r"^(\d+\.|-)\s+", lines[i].strip()):
                item_txt = re.sub(r"^(\d+\.|-)\s+", "", lines[i].strip())
                items.append(f"<li>{format_inline(item_txt)}</li>")
                i += 1
            blocks.append(("flow", f"<{tag}>{''.join(items)}</{tag}>"))
            continue
        p_lines = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not any(lines[i].strip().startswith(pfx) for pfx in ("#", "---", "![", "|", "```", "$$", "- ")) and not re.match(r"^\d+\.\s+", lines[i].strip()):
            p_lines.append(lines[i].strip())
            i += 1
        blocks.append(("flow", f"<p>{format_inline(' '.join(p_lines))}</p>"))

    parts = [
        "<header class='masthead'>",
        "<div class='kicker'><span class='kicker-tag'>RESEARCH ARTICLE</span><span class='kicker-sep'>|</span><span>UNDERWATER ACOUSTICS &amp; MARINE BIOACOUSTICS</span></div>",
        f"<h1>{title_html}</h1>",
        f"<div class='meta'>{meta_html}</div>",
        "<section class='abstract-box'>",
        "<div class='abs-label'>ABSTRACT</div>",
        "".join(abstract_paras),
        "</section>",
        f"<div class='term-note'>{term_html}</div>",
        "</header>",
    ]

    idx = 0
    n = len(blocks)
    while idx < n:
        kind, content = blocks[idx]
        if kind == "full":
            parts.append(content)
            idx += 1
        else:
            flow_buf = []
            while idx < n and blocks[idx][0] == "flow":
                flow_buf.append(blocks[idx][1])
                idx += 1
            trailing_heads = []
            while flow_buf and (flow_buf[-1].startswith("<h2>") or flow_buf[-1].startswith("<h3>")):
                trailing_heads.insert(0, flow_buf.pop())
            if flow_buf:
                parts.append("<div class='cols'>" + "\n".join(flow_buf) + "</div>")
            if trailing_heads and idx < n and blocks[idx][0] == "full":
                parts.append("<div class='keep-head'>" + "\n".join(trailing_heads) + blocks[idx][1] + "</div>")
                idx += 1
            elif trailing_heads:
                parts.append("<div class='cols'>" + "\n".join(trailing_heads) + "</div>")

    return "\n".join(parts)


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in md_text, "Em dash found in manuscript! Please remove all em dashes."
    body = build_sections(md_text)
    css = """
    @page {
      size: A4;
      margin: 19mm 17mm 19mm 17mm;
      @top-left {
        content: "RESEARCH ARTICLE";
        font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
        font-size: 6.8pt;
        font-weight: 700;
        letter-spacing: 0.9px;
        color: #991B1B;
        border-bottom: 0.5pt solid #CBD5E1;
        padding-bottom: 3pt;
        margin-bottom: 6pt;
      }
      @top-right {
        content: "Underwater Vessel Noise & South African Coastal Soundscapes";
        font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
        font-size: 6.8pt;
        color: #64748B;
        border-bottom: 0.5pt solid #CBD5E1;
        padding-bottom: 3pt;
        margin-bottom: 6pt;
      }
      @bottom-left {
        content: "Zindi Underwater Vessel Noise Challenge (French Embassy in South Africa)  |  Samuel Donkor (samwell)";
        font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
        font-size: 6.8pt;
        color: #64748B;
        border-top: 0.5pt solid #E2E8F0;
        padding-top: 4pt;
      }
      @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
        font-size: 7.0pt;
        font-weight: 600;
        color: #334155;
        border-top: 0.5pt solid #E2E8F0;
        padding-top: 4pt;
      }
    }
    @page :first {
      margin-top: 15mm;
      @top-left { content: none; border: none; }
      @top-right { content: none; border: none; }
    }

    * { box-sizing: border-box; }
    body {
      font-family: Charter, "Iowan Old Style", Georgia, "Times New Roman", serif;
      font-size: 9.0pt;
      line-height: 1.50;
      color: #1E293B;
      margin: 0;
      padding: 0;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }

    /* Nature-style Page-1 Masthead */
    .masthead {
      margin-bottom: 14px;
    }
    .kicker {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.4pt;
      letter-spacing: 1.1px;
      color: #475569;
      border-top: 2.2pt solid #0F172A;
      padding-top: 6px;
      margin-bottom: 8px;
      font-weight: 600;
    }
    .kicker-tag { color: #991B1B; font-weight: 800; }
    .kicker-sep { margin: 0 8px; color: #CBD5E1; }
    h1 {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 16.5pt;
      font-weight: 700;
      line-height: 1.24;
      color: #0F172A;
      margin: 0 0 8px 0;
      letter-spacing: -0.25px;
    }
    .meta {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.9pt;
      line-height: 1.45;
      color: #475569;
      margin-bottom: 12px;
      padding-bottom: 8px;
      border-bottom: 0.75pt solid #CBD5E1;
    }
    .abstract-box {
      background: #F8FAFC;
      border-left: 2.8pt solid #991B1B;
      padding: 11px 15px 9px 15px;
      margin: 0 0 10px 0;
      border-radius: 0 3px 3px 0;
    }
    .abs-label {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.6pt;
      font-weight: 800;
      letter-spacing: 1.2px;
      color: #991B1B;
      margin-bottom: 5px;
    }
    .abstract-box p {
      font-size: 8.75pt;
      line-height: 1.48;
      margin: 0 0 7px 0;
      text-align: justify;
      color: #0F172A;
    }
    .abstract-box p:last-child { margin-bottom: 0; }
    .term-note {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.7pt;
      line-height: 1.42;
      color: #475569;
      padding: 6px 10px;
      background: #FFFFFF;
      border-top: 0.5pt solid #E2E8F0;
      border-bottom: 0.75pt solid #CBD5E1;
    }

    /* Balanced Two-Column Editorial Sections */
    .cols {
      column-count: 2;
      column-gap: 7.2mm;
      margin-bottom: 10px;
    }
    .keep-head { page-break-inside: avoid; }
    h2 {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 10.6pt;
      font-weight: 700;
      color: #0F172A;
      margin: 14px 0 6px 0;
      padding-bottom: 3px;
      border-bottom: 1pt solid #0F172A;
      break-after: avoid;
      page-break-after: avoid;
    }
    .cols > h2:first-child { margin-top: 4px; }
    h3 {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 9.2pt;
      font-weight: 700;
      color: #1E3A5F;
      margin: 10px 0 4px 0;
      break-after: avoid;
      page-break-after: avoid;
    }
    p {
      margin: 0 0 7.5px 0;
      text-align: justify;
      hyphens: auto;
      orphans: 3;
      widows: 3;
    }
    ul, ol {
      margin: 4px 0 8px 15px;
      padding: 0;
    }
    li {
      margin-bottom: 5.5px;
      text-align: justify;
      hyphens: auto;
    }

    /* Clean boxless editorial monospace (zero cluttered gray pills) */
    code {
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 7.75pt;
      background: none;
      padding: 0;
      color: #1E3A5F;
      hyphens: none;
    }
    table code, .tcap code, .tfn code {
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 6.9pt;
      color: #334155;
      background: none;
      padding: 0;
    }
    pre.codeblock {
      background: #F8FAFC;
      border: 0.75pt solid #CBD5E1;
      border-left: 2.5pt solid #1E3A5F;
      border-radius: 3px;
      padding: 8px 12px;
      margin: 8px 0 12px 0;
      font-size: 7.45pt;
      line-height: 1.44;
      page-break-inside: avoid;
    }
    pre.codeblock code { color: #0F172A; font-size: 7.45pt; }

    /* Display & Inline Math */
    .math {
      font-family: Charter, "Times New Roman", Georgia, serif;
      font-size: 9.1pt;
    }
    .tmath {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: inherit;
    }
    .eq-wrap {
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: #F8FAFC;
      border-top: 0.6pt solid #E2E8F0;
      border-bottom: 0.6pt solid #E2E8F0;
      padding: 7px 14px;
      margin: 10px 0 12px 0;
      page-break-inside: avoid;
    }
    .eq {
      font-family: Charter, "Times New Roman", Georgia, serif;
      font-size: 9.5pt;
      text-align: center;
      flex: 1;
      color: #0F172A;
    }
    .rad { border-top: 0.75pt solid #0F172A; padding-top: 1px; }
    .eq-num {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 8.2pt;
      color: #64748B;
      margin-left: 12px;
    }

    /* Nature-Style Full-Width Figures */
    figure.fig {
      margin: 12px 0 14px 0;
      padding: 0;
      page-break-inside: avoid;
      text-align: center;
    }
    figure.fig img {
      width: 100%;
      max-height: 67mm;
      object-fit: contain;
      display: block;
      margin: 0 auto 6px auto;
    }
    figcaption.cap {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.75pt;
      line-height: 1.42;
      color: #334155;
      text-align: left;
      padding-top: 4px;
      border-top: 0.5pt solid #E2E8F0;
    }
    .cap-lead { font-weight: 700; color: #0F172A; }

    /* Nature Communications–Grade Booktabs Tables */
    .tbl-wrap {
      margin: 12px 0 14px 0;
      page-break-inside: avoid;
    }
    .tcap {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 8.15pt;
      line-height: 1.38;
      color: #0F172A;
      text-align: left;
      margin-bottom: 5px;
    }
    .tfn {
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.05pt;
      line-height: 1.38;
      color: #475569;
      text-align: left;
      margin-top: 5px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
      font-size: 7.25pt;
      line-height: 1.28;
      font-variant-numeric: tabular-nums;
      border-top: 1.4pt solid #0F172A;
      border-bottom: 1.4pt solid #0F172A;
      background: #FFFFFF;
    }
    table.tbl-t2 { font-size: 7.0pt; }
    table.tbl-t3 { font-size: 7.15pt; }

    /* Booktabs 2-tier spanner headers with crisp cmidrule gaps */
    thead tr.spanner th {
      background: #FFFFFF;
      padding: 5px 3px 2px 3px;
      text-align: center;
      border: none;
      vertical-align: bottom;
    }
    .cmid {
      display: block;
      font-size: 6.7pt;
      font-weight: 700;
      letter-spacing: 0.2px;
      color: #334155;
      border-bottom: 0.75pt solid #94A3B8;
      padding-bottom: 2.5px;
      margin: 0 3px;
      white-space: nowrap;
    }
    thead tr.cols-hd th {
      background: #FFFFFF;
      color: #0F172A;
      font-weight: 700;
      border-bottom: 0.85pt solid #1E293B;
      padding: 3.5px 4px 5px 4px;
      vertical-align: bottom;
      white-space: nowrap;
    }
    .th-sub {
      font-size: 6.35pt;
      font-weight: 500;
      color: #64748B;
    }

    /* Section sub-header dividers inside Tables 1 & 3 */
    tbody tr.grp td {
      background: #F8FAFC;
      color: #334155;
      font-size: 6.75pt;
      font-weight: 700;
      font-style: italic;
      letter-spacing: 0.15px;
      padding: 3.5px 4px 3px 4px;
      border-top: 0.55pt solid #CBD5E1;
      border-bottom: 0.55pt solid #CBD5E1;
      text-align: left;
    }
    tbody tr.grp:first-child td {
      border-top: none;
    }

    /* Clean pure-white Booktabs rows (no noisy zebra stripes) */
    tbody td {
      padding: 4.0px 4px;
      border-bottom: 0.35pt solid #E5E7EB;
      color: #1E293B;
      vertical-align: middle;
      background: #FFFFFF;
    }
    tbody tr:last-child td { border-bottom: none; }

    /* Purposeful highlight tints for headline/flagged rows */
    tbody tr.row-win td {
      background: #FEF2F2;
      color: #0F172A;
    }
    tbody tr.row-win-alt td {
      background: #EFF6FF;
      color: #0F172A;
    }
    tbody tr.row-flag td {
      background: #FFFBEB;
      color: #0F172A;
    }
    tbody tr.row-mpa td {
      background: #F0FDFA;
      color: #0F172A;
    }

    /* Crisp numeric & CI typography */
    td.num {
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }
    td.nowrap { white-space: nowrap; }
    td.stage {
      font-weight: 700;
      color: #0F172A;
      white-space: nowrap;
    }
    td.role {
      color: #475569;
      white-space: nowrap;
    }
    .ci {
      color: #64748B;
      font-size: 6.35pt;
      font-weight: 400;
      margin-left: 1.5px;
    }
    td.ci-col {
      color: #475569;
      font-size: 6.55pt;
    }

    /* Fig. 3–matched station category dots in Table 2 */
    .dot {
      display: inline-block;
      width: 5.5px;
      height: 5.5px;
      border-radius: 50%;
      margin-right: 4.5px;
      vertical-align: middle;
      position: relative;
      top: -0.5px;
    }
    .dot-port { background: #C0392B; }
    .dot-flow { background: #E69F00; }
    .dot-corr { background: #334155; }
    .dot-mpa  { background: #009E73; }
    """
    html_doc = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
    HTML_PATH.write_text(html_doc, encoding="utf-8")

    cmd = [
        CHROME,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        f"file://{HTML_PATH}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    sz_mb = PDF_PATH.stat().st_size / (1024 * 1024)
    raw_pdf = PDF_PATH.read_bytes()
    n_pages = len(re.findall(rb"/Type\s*/Page\b", raw_pdf))
    print(f"Compiled {PDF_PATH.relative_to(ROOT)}: {n_pages} pages, {sz_mb:.2f} MB (Nature 2-col layout + Booktabs spanner tables, 0 em dashes)")


if __name__ == "__main__":
    main()

"""Look and shared pieces of the site: type, colours, boxes, tables, navigation.

The design follows the paper-style site of our data project (Source Serif 4 headings,
Source Sans 3 text, one teal accent, coloured boxes with one meaning each).
"""

from __future__ import annotations

import base64
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import store
import streamlit as st

FONTS = store.PROJECT / "web" / "assets" / "fonts"
SERIF = "'Source Serif 4', Georgia, 'Times New Roman', serif"
SANS = "'Source Sans 3', -apple-system, 'Segoe UI', Arial, sans-serif"

INK, MUTED, RULE, PAPER, WASH = "#16181D", "#5B616B", "#DAD8D1", "#FCFBF8", "#F2F0EA"
ACCENT = "#0B5F66"
# One colour per method family, used by every chart and tag.
FAMILY_COLOUR = {
    "Full cache": "#6B717B",
    "Sliding window": "#D27A50",
    "Heavy hitters": "#3E9C7E",
    "SnapKV": "#8A6BB0",
    "Quantized": "#3F7CC0",
    "No cache": "#B5B9BF",
}


def family_scale(families: list[str] | None = None) -> alt.Scale:
    """Colour scale for the given families (all of them by default), in a fixed order."""
    names = [f for f in FAMILY_COLOUR if families is None or f in families]
    return alt.Scale(domain=names, range=[FAMILY_COLOUR[f] for f in names])


# ---- Page setup ---------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _font_faces() -> str:
    faces = []
    for family, file in (
        ("Source Sans 3", "source-sans-3-latin-wght-normal.woff2"),
        ("Source Serif 4", "source-serif-4-latin-wght-normal.woff2"),
    ):
        encoded = base64.b64encode((FONTS / file).read_bytes()).decode("ascii")
        faces.append(
            f"@font-face{{font-family:'{family}';font-weight:200 900;font-display:swap;"
            f"src:url(data:font/woff2;base64,{encoded}) format('woff2');}}"
        )
    return "".join(faces)


CSS = """
.stApp { background: %(paper)s; color: %(ink)s; }
[data-testid="stMainBlockContainer"] { max-width: 880px; padding-top: 2.6rem; padding-bottom: 4rem; }
.stApp, .stApp p, .stApp li, .stApp td, .stApp th, .stApp label { font-family: %(sans)s; }
.stApp p, .stApp li { font-size: 1.04rem; line-height: 1.62; }
.stApp li { margin-bottom: .15rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: %(serif)s; color: %(ink)s; letter-spacing: -0.01em; }
.stApp h1 { font-size: 2.35rem; line-height: 1.14; font-weight: 600; }
.stApp h2 { font-size: 1.55rem; font-weight: 600; margin-top: 2.8rem; padding-bottom: .35rem;
            border-bottom: 1px solid %(rule)s; scroll-margin-top: 1rem; }
.stApp h3 { font-size: 1.18rem; font-weight: 600; margin-top: 1.3rem; }
.stApp h2 .num { color: %(accent)s; margin-right: .45rem; font-variant-numeric: tabular-nums; }
[data-testid="stHeaderActionElements"] { display: none; }
.stApp a { color: %(accent)s; }
[data-testid="stHeader"] { background: transparent; }

/* Sidebar: a table of contents. */
[data-testid="stSidebar"] { background: #F4F2EC; border-right: 1px solid %(rule)s; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .4rem; }
[data-testid="stSidebarNav"] { display: none; }
.toc-head { font-family: %(serif)s; font-size: 1.08rem; font-weight: 600; line-height: 1.3; color: %(ink)s; margin: 0 0 .2rem; }
.toc-sub { color: %(muted)s; font-size: .8rem; line-height: 1.4; margin: 0 0 .8rem; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a { padding: .28rem .5rem; border-radius: 4px; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a p { font-size: .95rem; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] { background: #E3EEEE; }
.toc-sections { margin: -.1rem 0 .45rem 1.35rem; padding-left: .7rem; border-left: 2px solid %(accent)s; }
.toc-sections a { display: block; text-decoration: none !important; color: %(ink)s !important;
                  font-size: .87rem; line-height: 1.35; padding: .2rem .3rem; border-radius: 3px; }
.toc-sections a:hover { background: #E8E5DC; }
.toc-sections a .n { color: %(accent)s; font-variant-numeric: tabular-nums; margin-right: .35rem; font-weight: 600; }

/* Motion: blocks rise in gently when a page opens. */
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div {
  animation: rise .55s cubic-bezier(.2,.7,.2,1) both; }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div:nth-child(n+3) { animation-delay: .05s; }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div:nth-child(n+5) { animation-delay: .1s; }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div:nth-child(n+7) { animation-delay: .15s; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

/* Expanders: quiet cards. */
[data-testid="stExpander"] details { border: 1px solid %(rule)s; border-radius: 4px; background: #fff; }
[data-testid="stExpander"] summary p { font-weight: 600; font-size: 1rem; }
[data-testid="stExpander"] summary:hover p { color: %(accent)s; }

.kicker { font-family: %(sans)s; text-transform: uppercase; letter-spacing: .12em; font-size: .78rem;
          color: %(accent)s; font-weight: 700; margin: 0 0 .5rem; }
.byline { color: %(muted)s; font-size: 1rem; margin-top: -.3rem; }
.abstract { background: %(wash)s; border-left: 3px solid %(accent)s; padding: 1.1rem 1.35rem;
            margin: 1.4rem 0 1.6rem; }
.abstract p { margin: .3rem 0; font-size: 1.01rem; }
.abstract b.label { font-variant: small-caps; letter-spacing: .06em; color: %(accent)s; }
.question { font-family: %(serif)s; font-size: 1.4rem; line-height: 1.35; padding: .9rem 0 .9rem 1.3rem;
            border-left: 3px solid %(ink)s; margin: 1.2rem 0; }
.caption { color: %(muted)s; font-size: .9rem; line-height: 1.5; margin: -.2rem 0 1.4rem; }
.caption b { color: %(ink)s; }

/* Coloured boxes, one meaning each. */
.box { border-left: 4px solid; border-radius: 0 4px 4px 0; padding: .75rem 1.05rem .7rem; margin: 1rem 0 1.1rem; }
.box .lbl { font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; margin-bottom: .25rem; }
.box p, .box li { margin: .15rem 0; font-size: 1rem; }
.box ul { margin: .2rem 0 .1rem 1.1rem; padding: 0; }
.box.definition { background: #EDF3FA; border-color: #3F7CC0; } .box.definition .lbl { color: #2E63A3; }
.box.decision { background: #EAF5F1; border-color: #2E8B6E; } .box.decision .lbl { color: #22735A; }
.box.limit { background: #FCF4E2; border-color: #D4A23C; } .box.limit .lbl { color: #8A6A1E; }
.box.result { background: #F1EDF8; border-color: #7E5DB0; } .box.result .lbl { color: #5E4390; }
.box.note { background: #fff; border-color: %(rule)s; } .box.note .lbl { color: %(muted)s; }

.finding { display: grid; grid-template-columns: 2.2rem 1fr; gap: .2rem .7rem; margin: 1.1rem 0; }
.finding .n { font-family: %(serif)s; font-size: 1.6rem; color: %(accent)s; line-height: 1; }
.finding h4 { font-family: %(serif)s; font-size: 1.1rem; margin: 0 0 .2rem; }
.finding p { margin: 0; }
.stat-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: 1rem 0 1.4rem; }
.stat { border-top: 3px solid %(accent)s; padding-top: .45rem; }
.stat .v { font-family: %(serif)s; font-size: 1.45rem; white-space: nowrap; line-height: 1.1; }
.stat .l { color: %(muted)s; font-size: .85rem; line-height: 1.35; }
.tag { display: inline-block; font-size: .74rem; font-weight: 700; padding: .05rem .45rem; letter-spacing: .03em;
       border-radius: 10px; margin-right: .3rem; vertical-align: middle; }
.tag.baseline { background: #E7E8EA; color: #4A4F57; } .tag.proximity { background: #DDEDEE; color: %(accent)s; }
.tag.mixture { background: #ECE5F6; color: #5E4390; } .tag.fixed { background: #EAF5F1; color: #22735A; }
.tag.added { background: #FCF4E2; color: #8A6A1E; }
.strip { display: flex; gap: 3px; margin: .5rem 0 .3rem; }
.tok { flex: 1 1 0; min-width: 5px; height: 24px; border-radius: 2px; background: transparent; box-shadow: inset 0 0 0 1px #C9C6BD; }
.tok.kept, .tok.blur, .tok.q { box-shadow: none; }
.strip-key { display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .82rem; color: %(muted)s; margin: .6rem 0 .1rem; }
.strip-key span { display: inline-flex; align-items: center; gap: .4rem; }
.strip-key i { display: inline-block; width: 12px; height: 16px; border-radius: 2px; }
.tok.kept { background: %(accent)s; } .tok.blur { background: #8FC0C4; } .tok.q { background: %(ink)s; }
.tok.needle { outline: 2px solid #C2410C; outline-offset: 1px; }
.doc { border: 1px solid %(rule)s; background: #fff; border-radius: 4px; padding: .8rem 1rem; font-size: .95rem; line-height: 1.7; }
.doc mark { background: #E3EEEE; box-shadow: 0 0 0 1px %(accent)s; border-radius: 2px; }
.hyp { border: 1px solid %(rule)s; background: #fff; padding: .95rem 1.15rem .75rem; margin: .6rem 0 .8rem; border-radius: 4px; }
.hyp h4 { font-family: %(serif)s; margin: 0 0 .3rem; font-size: 1.12rem; }
.hyp .rule { font-family: %(serif)s; font-style: italic; color: %(ink)s; margin: .2rem 0; }
.pipeline { display: flex; gap: .6rem; margin: 1rem 0 1.4rem; }
.pipeline > div { flex: 1; min-width: 0; border-top: 3px solid %(accent)s; padding: .5rem .35rem 0; }
.pipeline .t { font-family: %(serif)s; font-weight: 600; font-size: 1.02rem; }
.pipeline .d { color: %(muted)s; font-size: .84rem; line-height: 1.4; margin-top: .25rem; }
.timeline { position: relative; margin: 1rem 0 1.5rem; padding-left: 1.6rem; border-left: 2px solid %(rule)s; }
.timeline .ev { position: relative; margin: 0 0 1.05rem; }
.timeline .ev::before { content: ""; position: absolute; left: -2.08rem; top: .3rem; width: .85rem; height: .85rem;
                        border-radius: 50%%; background: %(paper)s; border: 3px solid %(accent)s; }
.timeline .date { font-size: .78rem; font-weight: 700; color: %(accent)s; letter-spacing: .06em; text-transform: uppercase; }
.timeline .what { font-family: %(serif)s; font-weight: 600; font-size: 1.04rem; margin: .05rem 0 .15rem; }
.timeline p { margin: 0; font-size: .97rem; color: %(ink)s; }
.pager { display: flex; justify-content: space-between; gap: 1rem; margin-top: 3rem; }
.pager a { flex: 1; border: 1px solid %(rule)s; border-radius: 4px; padding: .7rem .9rem; text-decoration: none !important; background: #fff; }
.pager a:hover { border-color: %(accent)s; }
.pager .k { display: block; font-size: .75rem; color: %(muted)s; letter-spacing: .08em; text-transform: uppercase; }
.pager .t { font-family: %(serif)s; color: %(ink)s; font-size: 1.05rem; font-weight: 600; }
.pager .right { text-align: right; }
.footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid %(rule)s; color: %(muted)s; font-size: .85rem; }
table.paper { border-collapse: collapse; width: 100%%; font-size: .93rem; margin: .4rem 0 .6rem; background: #fff; }
table.paper th { text-align: right; font-weight: 600; border-bottom: 1.5px solid %(ink)s; padding: .4rem .55rem; background: %(wash)s; }
table.paper th:first-child, table.paper td:first-child { text-align: left; }
table.paper td { text-align: right; padding: .35rem .55rem; border-bottom: 1px solid %(rule)s; font-variant-numeric: tabular-nums; vertical-align: top; }
table.paper.text td, table.paper.text th { text-align: left; }
table.paper tr.sep td { border-top: 1.5px solid %(ink)s; }
table.paper td.best { font-weight: 700; background: #EAF5F1; }
table.paper td.tie { font-weight: 700; color: %(muted)s; }
"""


def setup() -> None:
    """Fonts, page style and chart theme; call once per run."""
    style = CSS % {
        "paper": PAPER,
        "ink": INK,
        "muted": MUTED,
        "rule": RULE,
        "wash": WASH,
        "accent": ACCENT,
        "serif": SERIF,
        "sans": SANS,
    }
    st.html(f"<style>{_font_faces()}{style}</style>")
    alt.theme.register("paper", enable=True)(_altair_theme)


def _altair_theme() -> dict:
    return {
        "config": {
            "background": "transparent",
            "font": SANS,
            "view": {"stroke": None},
            "axis": {
                "labelColor": MUTED,
                "titleColor": MUTED,
                "titleFontWeight": 400,
                "labelFontSize": 12,
                "titleFontSize": 12,
                "gridColor": RULE,
                "domainColor": "#8A8F97",
                "tickColor": "#8A8F97",
            },
            "legend": {
                "labelFontSize": 12,
                "titleFontSize": 12,
                "titleFontWeight": 400,
                "labelColor": INK,
                "titleColor": MUTED,
                "orient": "top",
            },
            "header": {"labelFontSize": 13, "labelColor": INK, "titleFontWeight": 400},
            "title": {"font": SERIF, "fontSize": 15, "anchor": "start", "color": INK},
        }
    }


# ---- Navigation ---------------------------------------------------------------------


def sidebar(pages: dict, current: str) -> None:
    """Table of contents: every page, and the numbered sections of the open one."""
    import nav

    with st.sidebar:
        html(f'<p class="toc-head">{store.TITLE}</p><p class="toc-sub">{store.SUBTITLE}</p>')
        for p in nav.PAGES:
            st.page_link(pages[p.key], label=f"{p.number}. {p.title}", icon=p.icon)
            if p.key == current:
                links = "".join(
                    f'<a href="#{a}" target="_self"><span class="n">{p.number}.{i}</span>{escape(t)}</a>'
                    for i, (a, t) in enumerate(p.sections, 1)
                )
                html(f'<div class="toc-sections">{links}</div>')
        html(
            f'<p class="toc-sub" style="margin-top:1.2rem">{" · ".join(store.TEAM)}<br>'
            f'<a href="{store.REPOSITORY}">Code and data on GitHub</a></p>'
        )


def pager(pages: dict, current: str) -> None:
    """Previous and next page, at the bottom of every page."""
    import nav

    keys = [p.key for p in nav.PAGES]
    i = keys.index(current)
    cols = st.columns(2)
    if i > 0:
        prev = nav.PAGES[i - 1]
        with cols[0]:
            st.page_link(pages[prev.key], label=f"← {prev.number}. {prev.title}")
    if i < len(keys) - 1:
        nxt = nav.PAGES[i + 1]
        with cols[1]:
            st.page_link(pages[nxt.key], label=f"{nxt.number}. {nxt.title} →")


# ---- Text helpers -------------------------------------------------------------------


def html(markup: str) -> None:
    """Raw HTML (only ever built from our own strings or escaped text)."""
    st.markdown(markup, unsafe_allow_html=True)


def header(kicker: str, title: str, lead: str | None = None) -> None:
    """Kicker, page title and lead paragraph."""
    html(f'<p class="kicker">{escape(kicker)}</p>')
    st.markdown(f"# {title}")
    if lead:
        html(f'<p class="byline">{lead}</p>')


def section(page: str, anchor: str) -> None:
    """A numbered section heading with the anchor the sidebar links to."""
    import nav

    number, _, title = nav.section_title(page, anchor).partition(" ")
    st.header(f":primary[{number}]&nbsp; {title}", anchor=anchor)


def box(kind: str, body: str, label: str | None = None) -> None:
    """A coloured box. kind: definition, decision, limit, result or note."""
    names = {
        "definition": "Definition",
        "decision": "Our decision",
        "limit": "Limitation",
        "result": "Key result",
        "note": "Note",
    }
    html(f'<div class="box {kind}"><div class="lbl">{escape(label or names[kind])}</div>{body}</div>')


def caption(label: str, text: str) -> None:
    """A figure or table caption."""
    html(f'<p class="caption"><b>{escape(label)}.</b> {text}</p>')


def callout(text: str, warn: bool = False) -> None:
    """A plain note, or a limitation when ``warn``."""
    box("limit" if warn else "note", f"<p>{text}</p>")


def finding(number: int, title: str, text: str) -> None:
    """A numbered finding with a title."""
    html(f'<div class="finding"><div class="n">{number}</div><div><h4>{title}</h4><p>{text}</p></div></div>')


def stats(items: list[tuple[str, str]]) -> None:
    """A row of four headline numbers with their labels."""
    cells = "".join(
        f'<div class="stat"><div class="v">{v}</div><div class="l">{label}</div></div>' for v, label in items
    )
    html(f'<div class="stat-row">{cells}</div>')


def text_table(frame: pd.DataFrame) -> None:
    """A table of words (left-aligned, wrapping), for decisions and comparisons."""
    head = "".join(f"<th>{escape(str(c))}</th>" for c in frame.columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in frame.itertuples(index=False))
    html(f'<table class="paper text"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def footer() -> None:
    """Authors, course, sources and a link to the code, at the bottom of every page."""
    html(
        '<div class="footer">'
        f"{' · '.join(store.TEAM)}<br>{store.COURSE}<br>"
        "Model: Qwen2.5-0.5B-Instruct (Apache 2.0). Text: synthetic haystacks and WikiText-103. "
        "Every number on this site is read from the saved run, never typed by hand. "
        f'Code and results: <a href="{store.REPOSITORY}">{store.REPOSITORY.removeprefix("https://")}</a>.'
        "</div>"
    )


def score_table(
    frame: pd.DataFrame,
    columns: list[str],
    tie_margin: float = 0.3,
    rows_after_sep: tuple[str, ...] = (),
    higher_is_better: tuple[str, ...] = (),
    formats: dict[str, str] | None = None,
    eligible: pd.Series | None = None,
) -> None:
    """A paper-style table of scores with the best of each column bold.

    Lower is better unless the column is in ``higher_is_better``. Values within
    ``tie_margin`` of the best are marked in grey: differences that small are not a ranking.
    When ``eligible`` (a boolean per row) is given, only those rows can be marked best,
    so a method that saves memory by failing is not highlighted for it.
    """
    formats = formats or {}
    head = "".join(f"<th>{escape(c)}</th>" for c in ["", *columns])
    body = []
    sign = {c: -1 if c in higher_is_better else 1 for c in columns}
    pool = frame if eligible is None else frame[eligible.reindex(frame.index).fillna(False).astype(bool)]
    minima = {c: (sign[c] * pool[c]).min() for c in columns}
    for label, row in frame.iterrows():
        if eligible is not None and not bool(eligible.get(label, False)):
            cells = [f"<td>{escape(str(label))}</td>"]
            cells += [
                "<td></td>" if pd.isna(row[c]) else f"<td>{format(row[c], formats.get(c, '.1f'))}</td>" for c in columns
            ]
            sep = ' class="sep"' if label in rows_after_sep else ""
            body.append(f"<tr{sep}>{''.join(cells)}</tr>")
            continue
        cells = [f"<td>{escape(str(label))}</td>"]
        for c in columns:
            v = row[c]
            cls = ""
            if pd.isna(v):
                cells.append("<td></td>")
                continue
            if np.isclose(sign[c] * v, minima[c]):
                cls = "best"
            elif sign[c] * v - minima[c] <= tie_margin:
                cls = "tie"
            cells.append(f'<td class="{cls}">{format(v, formats.get(c, ".1f"))}</td>')
        sep = ' class="sep"' if label in rows_after_sep else ""
        body.append(f"<tr{sep}>{''.join(cells)}</tr>")
    html(f'<table class="paper"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def merge_labels(frame: pd.DataFrame, x: str, y: str, name: str = "name") -> pd.Series:
    """Point labels where methods that land on the same spot share one label instead of overprinting."""
    spot = frame[x].round(0).astype(str) + "/" + frame[y].round(0).astype(str)
    tags = frame.groupby(spot)[name].transform(lambda names: " · ".join(names))
    return tags.where(~spot.duplicated(), "")


def place_labels(
    frame: pd.DataFrame,
    x: str,
    y: str,
    tag: str = "tag",
    x_domain: tuple[float, float] = (0, 105),
    y_domain: tuple[float, float] = (0, 100),
    size: tuple[int, int] = (780, 380),
    lines: list[tuple[float, float, float]] = (),
) -> pd.Series:
    """Where to write each point's label (right, left, above or below) so labels do not overprint.

    Labels are placed one by one, longest first; each takes the first side whose box
    (estimated at 6 px per character, 14 px high) fits in the chart and misses every
    label already placed and every dot.
    """
    width, height = size
    px = (frame[x] - x_domain[0]) / (x_domain[1] - x_domain[0]) * width
    py = height - (frame[y] - y_domain[0]) / (y_domain[1] - y_domain[0]) * height
    dots = [(cx - 7, cy - 7, cx + 7, cy + 7) for cx, cy in zip(px, py, strict=True)]
    taken: list[tuple[float, float, float, float]] = []
    for x1, x2, ly in lines:  # horizontal lines drawn on the chart, in data units
        a = (x1 - x_domain[0]) / (x_domain[1] - x_domain[0]) * width
        b = (x2 - x_domain[0]) / (x_domain[1] - x_domain[0]) * width
        cy = height - (ly - y_domain[0]) / (y_domain[1] - y_domain[0]) * height
        taken.append((min(a, b) + 8, cy - 2, max(a, b) + 8, cy + 2))
    where = pd.Series("right", index=frame.index)

    def box(side: str, cx: float, cy: float, w: float) -> tuple[float, float, float, float]:
        return {
            "right": (cx + 9, cy - 7, cx + 9 + w, cy + 7),
            "left": (cx - 9 - w, cy - 7, cx - 9, cy + 7),
            "above": (cx - w / 2, cy - 23, cx + w / 2, cy - 9),
            "below": (cx - w / 2, cy + 9, cx + w / 2, cy + 23),
        }[side]

    def clear(b: tuple[float, float, float, float]) -> bool:
        inside = b[0] >= 0 and b[2] <= width + 40 and b[1] >= -10 and b[3] <= height + 10
        return inside and not any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] for o in taken + dots)

    order = frame[tag].str.len().sort_values(ascending=False).index
    for i in order:
        text = frame.at[i, tag]
        if not text:
            continue
        w = 6.0 * len(text)
        cx, cy = px[i], py[i]
        own = (cx - 7, cy - 7, cx + 7, cy + 7)
        dots.remove(own)
        options = [box(side, cx, cy, w) for side in ("right", "left", "above", "below")]
        sides = [side for side, b in zip(("right", "left", "above", "below"), options, strict=True) if clear(b)]
        side = sides[0] if sides else "right"
        where[i] = side
        taken.append(box(side, cx, cy, w))
        dots.append(own)
    return where


def point_labels(base: alt.Chart, where: str = "where", tag: str = "tag") -> list[alt.Chart]:
    """Text layers that write each label on the side chosen by :func:`place_labels`."""
    style = {
        "right": {"align": "left", "dx": 9, "dy": 0},
        "left": {"align": "right", "dx": -9, "dy": 0},
        "above": {"align": "center", "dx": 0, "dy": -14},
        "below": {"align": "center", "dx": 0, "dy": 15},
    }
    return [
        *[
            base.transform_filter(alt.datum[where] == side)
            .mark_text(fontSize=11, color=MUTED, baseline="middle", **kw)
            .encode(text=f"{tag}:N")
            for side, kw in style.items()
        ]
    ]

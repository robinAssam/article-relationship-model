"""The start page's picture of how a search works: one question, followed through.

    st.html(how_it_works(theme))

Streamlit removes SVG from a page's HTML, so the cards and labels are ordinary
elements and only the lines between them are drawn, as background images.
"""

from __future__ import annotations

from urllib.parse import quote

from src.theme import Theme

# The example is real: tests/test_illustration.py checks it against the annotations.
STATEMENT = "7:448(2).a"
LABELS = [  # in the question, in the statement
    ("doctor", "care provider"),  # similar, not the same
    ("patient", "patient"),
    (None, "treatment"),
    ("informs", "informs"),
    ("risks", "risks"),
]
REFERS = "7:457"  # cites the article of STATEMENT
SHARES = {"7:454": "treatment", "7:446": "patient"}  # article: a label it shares with it

WIDTH, HEIGHT = 270, 190  # of each of the three scenes, in px


def _lines(body: str, width: int = WIDTH, height: int = HEIGHT) -> str:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'fill="none" stroke-width="2" stroke-linecap="round">{body}</svg>')
    return f"background-image: url('data:image/svg+xml,{quote(svg)}')"


def _at(left: int, top: int, width: int, height: int, delay: float) -> str:
    return (f"left:{left}px;top:{top}px;width:{width}px;height:{height}px;"
            f"animation-delay:{delay:.2f}s")


def _split(t: Theme) -> str:
    lines = _lines(f'<path stroke="{t.neutral}" d="M112 95 C130 95 120 42 138 42 '
                   f'M112 95 C130 95 120 148 138 148"/>')
    parts = [("Not told about the risks", ("doctor", "risks")), ("Has nerve damage", ("patient", "damage"))]
    return (
        f'<div class="how-lines" style="{lines};animation-delay:.25s"></div>'
        f'<div class="how-card how-question" style="{_at(0, 30, 112, 130, 0)}">'
        "The surgeon never told me the risks. Now I have nerve damage.</div>"
        + "".join(
            f'<div class="how-card how-part" style="{_at(138, top, 132, 84, delay)}">{text}'
            f'<div>{"".join(f"<span>{label}</span>" for label in labels)}</div></div>'
            for (text, labels), top, delay in zip(parts, (0, 106), (0.35, 0.5)))
    )


def _compare(t: Theme) -> str:
    left_y = iter((49, 83, 129, 163))
    html, paths = "", ""
    for i, (asked, law) in enumerate(LABELS):
        y = 38 + 34 * i
        kind = "" if asked else " how-unmatched"
        html += f'<div class="how-label{kind}" style="{_at(160, y - 13, 110, 26, 0.9)}">{law}</div>'
        if not asked:
            continue
        x, y0 = 82, next(left_y)
        same = asked == law
        dash = "" if same else ' stroke-dasharray="1 5"'
        paths += f'<path stroke="{t.accent}"{dash} d="M{x} {y0} C{x + 36} {y0} {x + 42} {y} 160 {y}"/>'
        html += (f'<div class="how-label" style="{_at(0, y0 - 13, 82, 26, 0.9)}">{asked}</div>'
                 f'<div class="how-sign" style="{_at(111, (y0 + y) // 2 - 10, 20, 20, 1.45)}">'
                 f'{"✓" if same else "≈"}</div>')
    return (
        f'<div class="how-lines how-draw" style="{_lines(paths)};animation-delay:1.1s"></div>'
        f'<div class="how-head" style="left:0;width:82px">Question</div>'
        f'<div class="how-head" style="left:160px;width:110px">Art. {STATEMENT.split("(")[0]}</div>{html}'
    )


def _link(t: Theme) -> str:
    lines = _lines(
        f'<path stroke="{t.second}" d="M158 22 C132 22 130 62 112 70 M122 71 L112 70 L118 62"/>'
        f'<path stroke="{t.neutral}" stroke-dasharray="1 5" d="M110 95 L158 95 M110 112 C132 120 130 168 158 168"/>')
    linked = [(REFERS, "refers to it"), *((a, f"shares {label}") for a, label in SHARES.items())]
    return (
        f'<div class="how-lines how-draw" style="{lines};animation-delay:1.9s"></div>'
        f'<div class="how-card how-best" style="{_at(0, 58, 108, 74, 1.7)}"><b>{STATEMENT.split("(")[0]}</b>'
        "best match<i></i></div>"
        + "".join(f'<div class="how-card how-article" style="{_at(160, 73 * i, 110, 44, 2.05 + 0.12 * i)}">'
                  f"<b>{article}</b>{why}</div>" for i, (article, why) in enumerate(linked))
    )


def how_it_works(t: Theme) -> str:
    """Three scenes joined by arrows; one below the other where they do not fit in a row."""
    arrow = _lines(f'<path stroke="{t.muted}" d="M3 15 C12 5 24 5 35 13 M26 14 L36 14 L34 4"/>', 40, 22)
    scenes = [
        (_split(t), "Your question is split into parts",
         "Each part says one legal thing and gets labels, such as doctor and risks."),
        (_compare(t), "Their labels are compared with the law",
         "The same label counts, and a similar one, such as doctor and care provider, counts partly."),
        (_link(t), "Links lead to related articles",
         "From the best match to articles that refer to it or share its labels."),
    ]
    figures = f'<div class="how-arrow" aria-hidden="true" style="{arrow}"></div>'.join(
        f'<figure><div class="how-scene" aria-hidden="true">{scene}</div>'
        f'<figcaption>{caption}<span class="sr-only">. {description}</span></figcaption></figure>'
        for scene, caption, description in scenes)
    return f"""
    <style>
    .how {{ container-type: inline-size; margin-top: 2rem; }}
    .how-row {{ display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
                max-width: 1000px; margin: 0 auto; }}
    .how figure {{ margin: 0; }}
    .how figcaption {{ width: {WIDTH}px; margin-top: 0.9rem; text-align: center;
                       color: {t.muted}; font-size: 0.95rem; }}
    .how-scene {{ position: relative; width: {WIDTH}px; height: {HEIGHT}px; font-size: 13px; line-height: 1.35; }}
    .how-scene > div {{ position: absolute; box-sizing: border-box; }}
    .how-lines {{ inset: 0; }}
    .how-card {{ background: {t.panel}; border: 1px solid {t.neutral}; border-radius: 8px; padding: 8px 10px; }}
    .how-question {{ font-family: "Source Serif", Georgia, serif; border-radius: 14px 14px 14px 2px;
                     padding: 11px; }}
    .how-scene > .how-part {{ padding-right: 4px; display: flex; flex-direction: column;
                               justify-content: center; }}
    .how-part > div {{ margin-top: 6px; display: flex; gap: 4px; }}
    .how-part span, .how-label {{ background: {t.soft}; border: 1px solid {t.line}; border-radius: 999px;
                                  font-size: 12px; text-align: center; }}
    .how-part span {{ padding: 0 6px; }}
    .how-label {{ line-height: 24px; }}
    .how-unmatched {{ background: none; border-style: dashed; color: {t.muted}; }}
    .how-head {{ top: 0; text-align: center; color: {t.muted}; font-size: 12px; }}
    .how-sign {{ border-radius: 50%; background: {t.accent}; color: {t.page}; font-weight: 700;
                 font-size: 12px; line-height: 20px; text-align: center; }}
    .how-card b {{ display: block; font-family: "Source Serif", Georgia, serif; font-size: 14px; }}
    .how-article {{ padding: 3px 10px; font-size: 12px; }}
    .how-best {{ border: 2px solid {t.accent}; }}
    .how-best b {{ font-size: 18px; color: {t.accent}; }}
    .how-best i {{ display: block; height: 5px; margin-top: 5px; border-radius: 3px; background: {t.mark}; }}
    .how-arrow {{ flex: none; width: 40px; height: 22px; margin-bottom: 2.2rem; }}
    @container (max-width: 900px) {{
        .how-row {{ flex-direction: column; gap: 1rem; }}
        .how-arrow {{ transform: rotate(90deg); margin: 0.4rem 0; }}
    }}

    /* Played once, in the order of the steps */
    @keyframes how-in {{ from {{ opacity: 0; transform: translateY(6px); }} }}
    @keyframes how-out-of-question {{ from {{ opacity: 0; transform: translateX(-40px); }} }}
    @keyframes how-draw {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0); }} }}
    .how-scene > div {{ animation: how-in 300ms ease-out backwards; }}
    .how-scene > .how-part {{ animation-name: how-out-of-question; }}
    .how-scene > .how-draw {{ animation-name: how-draw; animation-duration: 450ms; }}
    </style>
    <div class="how"><div class="how-row">{figures}</div></div>"""

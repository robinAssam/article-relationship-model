"""Colour themes for the Streamlit pages, chosen per visitor.

    theme = use_theme()   # right after st.set_page_config
    theme_picker(theme)   # where the palette button should appear

The choice is kept in the page address (``?theme=forest``), so it survives a
reload and can be part of a link. Dark by default; the default theme is also
written out in .streamlit/config.toml, because Streamlit needs it before the
page's own code runs.

Streamlit has no public way to give each visitor their own theme: its config
is shared by everyone using the app. It does send the theme to each browser
separately, at the start of every run, so ``_install`` changes that one
message. This uses a private Streamlit function (tested with 1.66). If a later
version no longer has it, the page keeps the default theme and the picker is
not shown.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import streamlit as st

_STATE = "_theme_sent"  # session-state key read when Streamlit builds the message


@dataclass(frozen=True)
class Theme:
    label: str
    page: str          # page background
    panel: str         # cards, inputs, sidebar
    soft: str          # hover, chips
    line: str          # borders
    ink: str           # text
    muted: str         # secondary text
    accent: str        # links, buttons, titles
    mark: str          # charts: the main series
    mark_name: str     # what the explanations call that colour
    second: str        # charts: the second series
    second_name: str
    neutral: str       # charts: everything else
    dark: bool = True


# Each palette starts from a site people use for the same kind of work (looked
# up December 2026). mark/second pass the colour-blindness and contrast checks
# on their own panel colour.
THEMES: dict[str, Theme] = {
    # Harvey (harvey.ai): warm black, off-white text, serif headings. The gold is ours.
    "ink": Theme("Ink and gold", "#0f0e0d", "#1a1816", "#2a2723", "#3b3731", "#fafaf9", "#aaa69e",
                 "#dcb878", "#b98a3e", "gold", "#5f9be0", "blue", "#6f6b64"),
    # wetten.overheid.nl: the government blues (#154273, #007bc7), darkened.
    "statute": Theme("Statute blue", "#0b1a2c", "#12283f", "#1b3756", "#2c4f75", "#eef5fb", "#a3bbd2",
                     "#5cb8f2", "#2f94d6", "blue", "#e8703a", "orange", "#66809a"),
    # Legora (legora.com): deep green (#003d26) and warm grey.
    "forest": Theme("Forest", "#06150e", "#0b2318", "#143627", "#24513c", "#f3f1ec", "#a5b8ac",
                    "#6fd3a2", "#2fa873", "green", "#c77dd6", "purple", "#64796d"),
    # The default theme of football-alternative-scenarios.
    "navy": Theme("Navy and blue", "#0b1430", "#14204a", "#1f2e63", "#30427f", "#eef2ff", "#a5b3dc",
                  "#7fa5ff", "#5b8cff", "blue", "#e8703a", "orange", "#6b7bab"),
    "light": Theme("Light", "#fafaf9", "#ffffff", "#f0efec", "#dcdad5", "#1c1b19", "#66625b",
                   "#154273", "#2563a8", "blue", "#c9480f", "orange", "#87847d", dark=False),
}
DEFAULT = "ink"


def _fill(msg, theme: Theme) -> None:
    """Put the theme's colours in Streamlit's message; fonts stay as configured."""
    msg.base = msg.BaseTheme.DARK if theme.dark else msg.BaseTheme.LIGHT
    msg.primary_color = msg.link_color = theme.accent
    msg.background_color = theme.page
    msg.secondary_background_color = theme.panel
    msg.text_color = theme.ink
    msg.border_color = msg.dataframe_border_color = theme.line
    msg.dataframe_header_background_color = theme.panel
    msg.sidebar.background_color = theme.panel
    msg.sidebar.secondary_background_color = theme.soft


def _install() -> bool:
    """Send each session its own theme. False if this Streamlit cannot do it."""
    try:
        from streamlit.runtime.app_session import AppSession

        original = AppSession._create_new_session_message
    except (ImportError, AttributeError):
        return False
    if getattr(original, "themed", False):  # already done in this process
        return True

    @functools.wraps(original)
    def with_theme(self, *args, **kwargs):
        msg = original(self, *args, **kwargs)
        try:
            theme = self._session_state[_STATE]
        except (AttributeError, KeyError):
            return msg  # no choice made yet: the default from config.toml
        try:
            _fill(msg.new_session.custom_theme, theme)
        except (AttributeError, TypeError, ValueError):
            pass  # the message changed shape: keep the default
        return msg

    with_theme.themed = True
    AppSession._create_new_session_message = with_theme
    return True


def use_theme() -> Theme:
    """The visitor's theme. Restarts the run once when it has just changed."""
    if not _install():
        return THEMES[DEFAULT]
    theme = THEMES.get(st.query_params.get("theme", DEFAULT), THEMES[DEFAULT])
    if st.session_state.get(_STATE, THEMES[DEFAULT]) != theme:
        st.session_state[_STATE] = theme
        st.rerun()  # the new run's opening message carries the colours
    return theme


def _choose() -> None:
    name = st.session_state["theme_pick"]
    if name == DEFAULT:
        st.query_params.pop("theme", None)
    else:
        st.query_params["theme"] = name


def theme_picker(theme: Theme) -> None:
    """A palette button that opens the list of themes, each with a sample."""
    if not _install():
        return
    # A sample is the page colour with the accent in the corner.
    samples = "".join(
        f".st-key-theme_pick label:has(input[value='{i}']) p::before "
        f"{{ background: linear-gradient(135deg, {t.page} 58%, {t.accent} 58%); }}"
        for i, t in enumerate(THEMES.values())
    )
    st.session_state["theme_pick"] = next(name for name, t in THEMES.items() if t == theme)
    # Streamlit darkens the accent on an open or hovered button: unreadable on dark pages.
    st.html(f"<style>[data-testid=stPopoverButton]:is(:hover, :focus, [aria-expanded=true]) "
            f"{{ color: {theme.accent} !important; }}</style>")
    with st.popover("Theme", icon=":material/palette:", type="tertiary"):
        st.radio("Theme", list(THEMES), format_func=lambda name: THEMES[name].label,
                 key="theme_pick", on_change=_choose, label_visibility="collapsed")
        st.html(
            "<style>.st-key-theme_pick [role=radiogroup] p::before { content: ''; "
            "display: inline-block; "
            "width: 30px; height: 18px; margin-right: 10px; vertical-align: -4px; "
            f"border: 1px solid #8a94a0; border-radius: 4px; }} {samples}</style>"
        )

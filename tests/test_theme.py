"""The themes: readable, in step with config.toml, and switched per visitor.

    python -m unittest tests.test_theme
"""

from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.proto.NewSession_pb2 import CustomThemeConfig  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import theme as themes  # noqa: E402


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two hex colours."""
    def luminance(colour: str) -> float:
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def small_page() -> None:
    import streamlit as st

    from src.theme import theme_picker, use_theme
    theme = use_theme()
    st.text_input("Question", key="question")
    theme_picker(theme)
    st.write(theme.label)


class ThemeTests(unittest.TestCase):
    def test_text_is_readable_on_every_surface(self):
        for name, t in themes.THEMES.items():
            for text in (t.ink, t.muted, t.accent):
                for surface in (t.page, t.panel, t.soft):
                    self.assertGreaterEqual(contrast(text, surface), 4.5, f"{name}: {text} on {surface}")
            for mark in (t.mark, t.second, t.neutral):
                for surface in (t.page, t.panel):
                    self.assertGreaterEqual(contrast(mark, surface), 3, f"{name}: {mark} on {surface}")
            # Words on a filled button
            self.assertGreaterEqual(contrast(t.page, t.accent), 4.5, name)

    def test_config_has_the_default_theme(self):
        config = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text())["theme"]
        msg = CustomThemeConfig()
        themes._fill(msg, themes.THEMES[themes.DEFAULT])
        self.assertEqual(config.pop("base"), "dark")
        for shared in ("headingFont", "headingFontSizes", "headingFontWeights", "baseRadius",
                       "showWidgetBorder"):  # the same in every theme
            config.pop(shared)
        side = config.pop("sidebar")
        snake = lambda key: "".join("_" + c.lower() if c.isupper() else c for c in key)  # noqa: E731
        self.assertEqual({snake(k): v for k, v in config.items()},
                         {f.name: v for f, v in msg.ListFields() if isinstance(v, str)})
        self.assertEqual({snake(k): v for k, v in side.items()},
                         {f.name: v for f, v in msg.sidebar.ListFields()})

    def test_picking_a_theme_keeps_the_question_and_the_address(self):
        page = AppTest.from_function(small_page).run()
        self.assertEqual(page.markdown[0].value, "Ink and gold")
        page.text_input(key="question").set_value("a question").run()
        page.radio(key="theme_pick").set_value("forest").run()
        self.assertFalse(page.exception)
        self.assertEqual(page.markdown[0].value, "Forest")
        self.assertEqual(page.query_params["theme"], "forest")
        self.assertEqual(page.text_input(key="question").value, "a question")
        page.radio(key="theme_pick").set_value(themes.DEFAULT).run()
        self.assertNotIn("theme", page.query_params)

    def test_an_unknown_theme_in_the_address_gives_the_default(self):
        page = AppTest.from_function(small_page)
        page.query_params["theme"] = "nonsense"
        self.assertEqual(page.run().markdown[0].value, "Ink and gold")

    def test_each_session_is_sent_its_own_theme(self):
        from streamlit.runtime.app_session import AppSession
        self.assertTrue(themes._install())
        # The wrapped function is Streamlit's own; only the colours come from here.
        original = AppSession._create_new_session_message.__wrapped__
        self.assertEqual(original.__name__, "_create_new_session_message")
        cell = next(c for c in AppSession._create_new_session_message.__closure__
                    if c.cell_contents is original)
        cell.cell_contents = lambda self: SimpleNamespace(
            new_session=SimpleNamespace(custom_theme=CustomThemeConfig()))
        try:
            sent = [AppSession._create_new_session_message(SimpleNamespace(_session_state=state))
                    .new_session.custom_theme.background_color
                    for state in ({themes._STATE: themes.THEMES["forest"]},
                                  {themes._STATE: themes.THEMES["light"]}, {})]
        finally:
            cell.cell_contents = original
        self.assertEqual(sent, [themes.THEMES["forest"].page, themes.THEMES["light"].page, ""])

    def test_without_streamlits_function_the_default_is_used_and_the_picker_hidden(self):
        install, themes._install = themes._install, lambda: False
        try:
            page = AppTest.from_function(small_page)
            page.query_params["theme"] = "forest"
            page.run()
            self.assertEqual(page.markdown[0].value, "Ink and gold")
            self.assertEqual(len(page.radio), 0)
        finally:
            themes._install = install


if __name__ == "__main__":
    unittest.main()

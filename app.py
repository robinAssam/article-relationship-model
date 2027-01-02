"""Statute Navigator: the Streamlit UI for the Article Relationship Model.

Run with (from the repo root):

    streamlit run app.py

A search page: describe a legal problem in plain Dutch or English, and the
app decomposes it into atoms (LLM), ranks the statutory articles, walks the
atom graph from the best matches, and shows the evidence. The sidebar has the
recent searches, the scoring parameters and the search by label.
"""

from __future__ import annotations

import hmac
import html
import math
import os
import re
import sys
import textwrap
from pathlib import Path

import pandas as pd
import streamlit as st


# Find the project root, so the app runs from any working directory
def _find_project_root(marker: str = "src/data/atom_table.py") -> Path:
    for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (p / marker).exists():
            return p
    # Fall back: assume this file sits at the project root
    here = Path(__file__).resolve().parent
    if (here / marker).exists():
        return here
    raise RuntimeError(f"Could not locate project root (no {marker} found)")


PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.atom_table import (  # noqa: E402
    build_atom_table, build_edge_table, build_semantic_lookup, classify_atom,
    compute_tag_weights, compute_tag_similarities, drop_synthetic,
    unique_tags_by_field, DEFAULT_SEMANTIC_MODEL, LIST_FIELDS,
)
from src.data.hierarchy import build_reference_edges, parse_article_id  # noqa: E402
from src.data.query import (  # noqa: E402
    embed_vocabulary, extend_semantic_lookup, rank_articles_for_query_atoms,
    text_to_query_atoms,
)
from src.data.reasoning import chained_reasoning  # noqa: E402
from src.data.statutes import official_url  # noqa: E402
from src.paths import ANNOTATIONS  # noqa: E402
from src.theme import theme_picker, use_theme  # noqa: E402


st.set_page_config(
    page_title="Statute Navigator",
    page_icon=":material/balance:",
    layout="wide",
)

# mark: the query's direct matches. second: explicit references between articles.
THEME = use_theme()
MARK, SECOND = THEME.mark_name, THEME.second_name  # for the explanations

st.html(
    f"""
    <style>
    /* Below the toolbar, which is 3.75rem high and takes the clicks above that */
    .block-container {{ max-width: 1180px; padding-top: 3.9rem; }}
    footer {{ visibility: hidden; }}
    /* Opaque, so that the page does not show through the toolbar when it scrolls */
    [data-testid="stHeader"] {{ background: {THEME.page}; }}
    [data-testid="stMain"] {{ scroll-padding-top: 4rem; }}
    /* Streamlit writes in white on the accent colour: too faint on gold */
    [data-testid="stChatInputSubmitButton"]:not(:disabled),
    [data-testid="stBaseButton-primaryFormSubmit"] {{ color: {THEME.page} !important; }}

    /* Keyboard focus, and edges of controls that stand out 3:1 from what is around them */
    :is(a, button, summary, input, textarea, [role=tab], [role=slider]):focus-visible {{
        outline: 2px solid {THEME.accent} !important; outline-offset: 2px; }}
    /* The search box shows it on its own edge */
    .st-key-q_input textarea:focus-visible {{ outline: none !important; }}
    .st-key-q_input [data-testid="stChatInput"]:focus-within > div {{
        border-color: {THEME.accent} !important; box-shadow: 0 0 0 1px {THEME.accent}; }}
    .st-key-q_input [data-testid="stChatInput"] > div,
    [data-baseweb="select"] > div, [data-baseweb="input"] {{ border-color: {THEME.neutral}; }}

    /* Streamlit's own icon font, for icons inside HTML */
    .icon {{ font-family: "Material Symbols Rounded"; font-weight: 400; font-style: normal;
             line-height: 1; vertical-align: -0.15em; letter-spacing: normal; white-space: nowrap; }}
    .st-key-to_top {{ position: absolute; }}  /* takes no room */
    .sr-only {{ position: absolute; width: 1px; height: 1px; overflow: hidden;
                clip-path: inset(50%); white-space: nowrap; }}

    .brand {{ font-family: "Source Serif", Georgia, serif; font-size: 1.15rem; font-weight: 600; }}
    .brand .icon {{ color: {THEME.accent}; font-size: 1.4rem; margin-right: 0.2rem; }}
    .lead {{ text-align: center; color: {THEME.muted}; font-size: 1.1rem; line-height: 1.5;
             max-width: 40rem; margin: 0 auto 0.8rem; }}
    .note {{ color: {THEME.muted}; font-size: 0.875rem; line-height: 1.5; margin: 0; }}
    div[class*="st-key-card_"] summary {{ color: {THEME.muted}; opacity: 1; }}
    .try-label {{ text-align: center; color: {THEME.muted}; font-size: 0.875rem; margin-top: 0.8rem; }}

    .query-title {{ font-family: "Source Serif", Georgia, serif; font-size: 1.6rem; font-weight: 600; margin: 0; padding: 0.6rem 0 0.3rem; }}

    .st-key-q_input textarea {{ font-size: 1.08rem; line-height: 1.5; }}
    :is(.st-key-examples, .st-key-presets) button {{
        border-radius: 999px; padding: 0.2rem 1rem; background: {THEME.panel}; }}
    :is(.st-key-examples, .st-key-presets) button:hover {{ background: {THEME.soft}; }}
    .st-key-recent button, .st-key-recent button > div {{ justify-content: flex-start; width: 100%; }}

    ol.steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: 1rem;
              list-style: none; margin: 2rem 0 0 !important; padding: 0 !important; }}
    ol.steps li {{ margin: 0; padding: 1.1rem 1.2rem; background: {THEME.panel};
                 border: 1px solid {THEME.line}; border-radius: 0.7rem; }}
    .steps .icon {{ font-size: 1.6rem; color: {THEME.accent}; }}
    .steps h2 {{ font-size: 1.1rem; font-weight: 600; margin: 0; padding: 0.4rem 0 0.2rem; }}
    .steps p {{ margin: 0; color: {THEME.muted}; font-size: 0.95rem; line-height: 1.5; }}

    div[class*="st-key-card_"] {{ background: {THEME.panel}; border: 1px solid {THEME.line};
                                  border-radius: 0.7rem; padding: 1.1rem 1.3rem;
                                  transition: border-color 120ms ease-out; }}
    div[class*="st-key-card_"]:hover {{ border-color: {THEME.neutral}; }}
    .crumb  {{ font-size: 0.875rem; color: {THEME.muted}; }}
    .result-head {{ display: flex; flex-wrap: wrap; justify-content: space-between;
                    align-items: center; gap: 0.2rem 1rem; }}
    .result-title {{ font-family: "Source Serif", Georgia, serif; font-size: 1.35rem;
                     font-weight: 600; margin: 0; padding: 0.15rem 0; }}
    .result-title a {{ color: {THEME.accent}; text-decoration: none; }}
    .result-title a:hover {{ text-decoration: underline; }}
    .result-title .icon {{ font-size: 1rem; }}
    .score {{ font-size: 0.875rem; color: {THEME.muted}; }}
    .score b {{ font-size: 1.05rem; color: {THEME.ink}; font-variant-numeric: tabular-nums; }}
    .scorebar {{ display: inline-block; width: 6rem; height: 6px; margin-left: 0.5rem;
                 vertical-align: middle; border-radius: 3px; background: {THEME.line}; overflow: hidden; }}
    .scorebar > span {{ display: block; height: 100%; background: {THEME.mark}; border-radius: 3px;
                        transform-origin: left; }}
    /* The words of the law are in serif; everything the app says about them is not */
    .law {{ font-family: "Source Serif", Georgia, serif; font-size: 1.02rem; line-height: 1.6;
            max-width: 70ch; margin: 0.3rem 0 0.5rem; }}

    .atom-row {{ margin: 0.25rem 0 0.9rem; line-height: 1.5; }}
    .why-part {{ margin: 0.5rem 0 0.15rem; }}
    .why-line {{ font-size: 0.9rem; line-height: 1.5; margin-left: 0.6rem; }}
    .chip {{ display: inline-block; padding: 2px 10px; margin: 3px 4px 0 0;
             border-radius: 999px; border: 1px solid {THEME.line}; background: {THEME.soft};
             font-size: 0.85rem; }}
    .chip b {{ font-weight: 500; color: {THEME.muted}; margin-right: 4px; }}

    .step {{ border-left: 3px solid {THEME.neutral}; padding: 0.1rem 0 0.6rem 0.9rem; }}
    .step.anchor {{ border-left-color: {THEME.mark}; }}
    .step.reference {{ border-left-color: {THEME.second}; }}
    .step h4 {{ font-size: 0.95rem; font-weight: 600; margin: 0; padding: 0; }}

    /* Short, and only when something appears: no movement for who asked for none */
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} }}
    @keyframes grow {{ from {{ transform: scaleX(0); }} }}
    div[class*="st-key-card_"], .steps li {{ animation: rise 220ms ease-out; }}
    .scorebar > span {{ animation: grow 400ms ease-out; }}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ animation: none !important; transition: none !important; }}
    }}
    </style>
    """
)


@st.cache_resource(show_spinner="Getting the law text and the language model ready. "
                                "After a restart this can take a minute…")
def load_pipeline() -> dict:
    """One-time pipeline load. Rebuilds only if the underlying files change."""
    # Real articles only: the synthetic Lunar corpus is a test fixture.
    df = drop_synthetic(build_atom_table(ANNOTATIONS))
    weights_idf = compute_tag_weights(df, method="idf")
    edges_weighted = build_edge_table(df, weights=weights_idf)
    ref_edges = build_reference_edges(df)

    # Semantic similarity is the slowest step: the first run downloads ~420 MB
    # and takes ~30 seconds. Subsequent runs are instant thanks to caching.
    from sentence_transformers import SentenceTransformer
    # EMBEDDING_MODEL lets a memory-constrained host swap in a smaller model
    # (e.g. sentence-transformers/all-MiniLM-L6-v2) without code changes.
    model = SentenceTransformer(_secret("EMBEDDING_MODEL") or DEFAULT_SEMANTIC_MODEL)
    sim_pairs = compute_tag_similarities(df, threshold=0.55, model=model)

    tags_by_field = unique_tags_by_field(df)
    return {
        "df": df,
        "model": model,
        "vocab_embeddings": embed_vocabulary(tags_by_field, model),
        "weights_idf": weights_idf,
        "edges_weighted": edges_weighted,
        "sem_lookup": build_semantic_lookup(sim_pairs),
        "ref_edges": ref_edges,
        "tags_by_field": tags_by_field,
        "taxonomy": {a: parse_article_id(a) for a in df["article_id"].unique()},
    }


PRESETS: dict[str, dict] = {
    "Patient asks to destroy their file": {
        "actors": ["patient", "care provider"],
        "acts": ["destroys"],
        "residual": ["file", "request"],
        "temporal": ["after request"],
    },
    "Poor record-keeping caused harm": {
        "actors": ["care provider", "patient"],
        "acts": ["compensates"],
        "legal_relations": ["obligation"],
        "residual": ["damage", "failure to perform", "file"],
    },
    "Hospital sued for a doctor's error": {
        "actors": ["employer", "subordinate", "third party"],
        "legal_relations": ["service relationship"],
        "residual": ["damage", "fault", "liability"],
    },
}

# What the label fields of an atom are called on the page
FIELD_NAMES = {
    "actors": "Who", "acts": "What they do", "legal_relations": "Legal relation",
    "residual": "Key terms", "temporal": "When", "geographical_domain": "Where",
    "explicit_references": "References", "hierarchies": "Hierarchy",
}

EXAMPLES: dict[str, str] = {
    "Risks never explained": (
        "De chirurg heeft mij voor de operatie nooit verteld wat de risico's waren "
        "of welke andere behandelingen er waren. Nu heb ik blijvende zenuwschade. "
        "Kan ik een schadevergoeding eisen?"
    ),
    "Doctor told my employer": (
        "Mijn huisarts heeft zonder mijn toestemming informatie over mijn diagnose "
        "aan mijn werkgever gegeven. Mag dat?"
    ),
    "Crown keeps falling out": (
        "Mijn tandarts heeft een kroon geplaatst die er steeds weer uitvalt. Hij weigert "
        "het gratis te herstellen. Kan ik de kosten van een andere tandarts op hem verhalen?"
    ),
}


def _query_template() -> dict:
    """Empty atom-shaped query with all fields present."""
    q: dict = {"atom_id": "UI_QUERY", "article_id": "UNKNOWN"}
    for field in LIST_FIELDS:
        q[field] = []
    return q


def _merge_query_atoms(atoms: list[dict]) -> dict:
    """Union the tags of several query atoms into one query for the walker."""
    q = _query_template()
    for atom in atoms:
        for field in LIST_FIELDS:
            for tag in atom.get(field, []):
                if tag not in q[field]:
                    q[field].append(tag)
    return q


def _secret(name: str) -> str | None:
    """Read a setting from the environment, else from .streamlit/secrets.toml.

    Hosting platforms (e.g. Hugging Face Spaces) pass secrets as environment
    variables; locally they live in the git-ignored secrets file.
    """
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file
        return None


def _load_api_key() -> None:
    """Make the API key available to the Anthropic client."""
    key = _secret("ANTHROPIC_API_KEY")
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key


def _check_password() -> bool:
    """Ask for APP_PASSWORD before showing the app. No password set = open app."""
    expected = _secret("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return True

    render_top_bar()
    st.title("Statute Navigator", anchor=False, text_alignment="center")
    st.html('<p class="lead">This demo is password protected.</p>')
    _, mid, _ = st.columns([2, 3, 2])
    with mid:
        with st.form("login", border=False):
            entered = st.text_input("Password", type="password")
            if st.form_submit_button("Enter", type="primary", width="stretch"):
                if hmac.compare_digest(entered.encode(), expected.encode()):
                    st.session_state["authenticated"] = True
                    st.rerun()
                st.error("Wrong password.")
    return False


@st.cache_data(show_spinner=False)
def decompose_question(question: str, vocabulary: dict[str, list[str]]) -> list[dict]:
    """LLM call, cached so re-running the same question costs nothing."""
    return text_to_query_atoms(question, vocabulary=vocabulary)


def _submit(search: dict) -> None:
    """Show this search, and put it on top of the recent ones."""
    st.session_state["submitted"] = search
    st.session_state["n_searches"] = st.session_state.get("n_searches", 0) + 1
    recent = [r for r in st.session_state.get("recent", []) if r != search]
    st.session_state["recent"] = [search, *recent][:5]
    # Keep the question in the box, so it can be corrected instead of retyped
    st.session_state["q_input"] = search["title"] if search["kind"] == "question" else ""


def _submit_question(text: str) -> None:
    text = (text or "").strip()
    if text:
        _submit({"kind": "question", "title": text})


def _on_search() -> None:
    """Chat-input callback: the submitted text is in session state under its key."""
    _submit_question(st.session_state.get("q_input"))


def _submit_labels(title: str, query: dict) -> None:
    _submit({"kind": "labels", "title": title, "query": query})


def _use_preset(title: str) -> None:
    query = _query_template()
    for field, values in PRESETS[title].items():
        query[field] = list(values)
    _submit_labels(title, query)


def _new_search() -> None:
    st.session_state.pop("submitted", None)
    st.session_state["q_input"] = ""


# Search settings, with the values they start at
SETTINGS = {"n_results": 5, "alpha": 0.5, "top_k": 3, "max_hops": 1, "min_edge_strength": 2.0}


def _reset_settings() -> None:
    st.session_state.update(SETTINGS)


def render_sidebar(df: pd.DataFrame, tags_by_field: dict[str, list[str]]) -> dict:
    for name, value in SETTINGS.items():
        st.session_state.setdefault(name, value)

    with st.sidebar:
        st.subheader("Recent searches", anchor=False)
        recent = st.session_state.get("recent", [])
        if not recent:
            st.html('<p class="note">Your searches in this visit appear here. '
                    "They are gone when you close the page.</p>")
        with st.container(key="recent", gap=None):
            for i, search in enumerate(recent):
                icon = "chat" if search["kind"] == "question" else "sell"
                st.button(_short(search["title"], 34), key=f"recent_{i}", type="tertiary",
                          icon=f":material/{icon}:", help=search["title"], width="stretch",
                          on_click=_submit, args=(search,))

        with st.expander("Search settings", icon=":material/tune:"):
            st.slider("Results shown", 3, 10, key="n_results")
            st.slider(
                "Weight of exact labels", 0.0, 1.0, step=0.05, key="alpha",
                help="Higher: the same label counts more. Lower: a label with a similar meaning "
                     "counts more. At 0.5 an exact match and a perfect similar match count equally.",
            )
            st.slider("Starting points for the graph", 1, 5, key="top_k")
            st.slider("Steps through the graph", 1, 2, key="max_hops")
            st.slider(
                "Minimum shared-label strength", 0.5, 5.0, step=0.5, key="min_edge_strength",
                help="How strongly two statements must share labels before the link is followed.",
            )
            st.button("Back to the standard settings", icon=":material/restart_alt:",
                      type="tertiary", on_click=_reset_settings,
                      disabled=all(st.session_state[k] == v for k, v in SETTINGS.items()))

        with st.expander("Search by label", icon=":material/sell:"):
            st.html('<p class="note">Pick labels from the law text yourself. '
                    "No AI model reads your question.</p>")
            query = _query_template()
            for field in ["actors", "acts", "legal_relations", "residual", "temporal",
                          "geographical_domain", "explicit_references", "hierarchies"]:
                query[field] = st.multiselect(
                    FIELD_NAMES[field], sorted(tags_by_field.get(field, [])), key=f"tag_{field}",
                )
            picked = [t for f in LIST_FIELDS for t in query[f]]
            st.button(
                "Search these labels", icon=":material/search:", width="stretch",
                on_click=_submit_labels, args=(", ".join(picked), query), disabled=not picked,
            )

        st.html(f'<p class="note">Searches {df["article_id"].nunique()} articles of Books 6 and 7 BW, '
                f"split into {len(df)} statements. The statements were drafted by an AI model and "
                "still need a check by hand.</p>")
    return {name: st.session_state[name] for name in SETTINGS}


def _esc(text: str) -> str:
    return html.escape(str(text))


def _crumb(taxonomy: dict) -> str:
    parts = [taxonomy.get("wetboek"), taxonomy.get("boek"),
             taxonomy.get("afdeling_name") or taxonomy.get("titel_name")]
    return " › ".join(_esc(p) for p in parts if p)


def _short(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _parts(n: int) -> str:
    return f"{n} part" if n == 1 else f"{n} parts"


def _chips(atom: dict) -> str:
    return "".join(
        f'<span class="chip"><b>{FIELD_NAMES[f]}</b>{_esc(t)}</span>'
        for f in LIST_FIELDS for t in atom.get(f, [])
    )


INFO = {
    "decomposition": (
        "An AI model broke your question into *atoms*: the smallest pieces that each "
        "say one legal thing. A part marked *fact / requirement* describes what "
        "happened; a part marked *consequence* describes what you want or what "
        "should follow.\n\n"
        "Each part gets labels (who acts, what they do, which terms matter) using the "
        "same scheme as the annotated statutes. That is what lets the system compare "
        "your question to the law label by label."
    ),
    "results_question": (
        "**What the match score means**\n\n"
        "Every statement in the law carries labels: who acts, what they do, and the "
        "key terms. Your question was split into {n} part(s), and each part got labels "
        "the same way. The match score measures how much those labels overlap:\n\n"
        "- A label both sides share adds to the score.\n"
        "- Rare labels count more than common ones. *Confidentiality* appears in few "
        "statements, so sharing it says a lot; *patient* appears almost everywhere, so "
        "it says little.\n"
        "- A label that is only *similar* (say *doctor* and *care provider*) counts "
        "partly, depending on how similar the two are.\n"
        "- Labels on either side that find no match pull the score down.\n\n"
        "For each part, an article is scored by its single best-matching statement, "
        "from **0** (nothing in common) to **1** (exactly the same labels). The number "
        "shown is the **average over all {n} part(s)**, so you can compare it between "
        "questions. *Covers 2 of 3 parts* counts the parts the article matches at "
        "all.\n\n"
        "There is no pass mark. A score tells you how much the labels overlap, not "
        "whether the article legally applies, so compare results with each other and "
        "read the article itself. Open **Why this score?** under a result to see "
        "exactly which labels matched."
    ),
    "results_labels": (
        "**What the match score means**\n\n"
        "Every statement in the law carries labels: who acts, what they do, and the "
        "key terms. The match score measures how much your labels overlap with the "
        "labels of an article's best-matching statement:\n\n"
        "- A label the statement also has adds to the score.\n"
        "- Rare labels count more than common ones. *Patient* appears almost "
        "everywhere, so sharing it says little; a specific act or term says a lot.\n"
        "- A label that is only *similar* to one of the statement's labels counts "
        "partly, depending on how similar the two are.\n"
        "- Labels on either side that find no match pull the score down.\n\n"
        "The score runs from **0** (nothing in common) to **1** (exactly the same "
        "labels). There is no pass mark: it measures overlap, not whether the article "
        "legally applies. Open **Why this score?** under a result to see exactly "
        "which labels matched."
    ),
    "chart": (
        "**Reading the chart**\n\n"
        "Each bar is one article's match score, the same number as in the result "
        f"list. The {MARK} bar is the best match.\n\n"
        "The axis always runs from 0 to 1, so you can compare charts from different "
        "searches. Hover over a bar to see the text that matched. Articles that "
        "matched nothing are left out."
    ),
    "graph_focused": (
        "**Reading the focused view**\n\n"
        f"**{MARK.capitalize()}** circles matched your question directly and sit in the centre; "
        "**grey** circles were reached by following links from them. A bigger circle "
        "means a higher match score.\n\n"
        f"An arrow in **{SECOND}** means one article explicitly refers to the other in its "
        "text, for example *without prejudice to article 448*. The arrow points to "
        "the article being cited.\n\n"
        "A **dotted line** means the two articles share concepts: the same actors, "
        "acts or terms. A thicker line means more, and more specific, shared concepts.\n\n"
        "The graph shows *why* articles are related, not whether they apply to your "
        "case. Hover over a circle for details."
    ),
    "graph_network": (
        "**Reading the network view**\n\n"
        "The same articles, placed so that linked articles pull towards each other: "
        "tightly connected groups end up close together.\n\n"
        f"**{MARK.capitalize()}** circles are the articles that matched your question directly "
        "(the starting points); **grey** ones were reached through the graph. A "
        f"**{SECOND} line** is an explicit reference between two articles; a **dotted "
        "line** means they share concepts. Circle size only marks starting points "
        "versus the rest; it does not show the score.\n\n"
        "The graph shows *why* articles are related, not whether they apply to your case."
    ),
    "trail": (
        "**Reading the trail**\n\n"
        "**Starting points** are the single legal statements (atoms) that matched "
        "your question best. Their number is the match score, from 0 to 1.\n\n"
        "**Linked statements** were reached by following a link. The small "
        "line under each says how:\n\n"
        "- *references* means one statement explicitly cites the other article;\n"
        "- *shares ...* lists the concepts both statements contain.\n\n"
        "The number next to a shared-concept link is its **strength**, not a 0-1 "
        "score. Each shared concept adds points, and rarer concepts add more, so "
        "higher means more and more specific overlap. Links weaker than the "
        "*Minimum shared-label strength* setting in the sidebar are not followed."
    ),
}


def section(title: str, subtitle: str = "", info: str | None = None, small: bool = False) -> None:
    """Section heading, with a button that explains it when ``info`` is given."""
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        (st.subheader if small else st.header)(title, anchor=False, width="content")
        if info:
            with st.popover("How to read this", icon=":material/help:", type="tertiary"):
                st.markdown(info)
    if subtitle:
        st.html(f'<p class="note">{_esc(subtitle)}</p>')


def render_top_bar() -> None:
    """The name, and on the right the buttons that are useful on every page."""
    with st.container(horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute", key="top_bar"):
        st.html('<div class="brand"><span class="icon" aria-hidden="true">balance</span> '
                "Statute Navigator</div>", width="content")
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            if "submitted" in st.session_state:
                st.button("New search", icon=":material/add:", type="tertiary", on_click=_new_search)
            theme_picker(THEME)


def render_search_box() -> None:
    # Grows with the text; Enter searches, Shift+Enter adds a line. Outside a container
    # Streamlit would pin it to the bottom of the window and scroll there.
    with st.container():
        st.chat_input("Describe your legal problem in English or Dutch", key="q_input",
                      on_submit=_on_search)


def render_start_page() -> None:
    st.title("Find the Dutch law behind your question", anchor=False, text_alignment="center")
    st.html('<p class="lead">Describe what happened. You get the articles of the Civil Code '
            "that match, and the reason for each one.</p>")
    _, mid, _ = st.columns([1, 8, 1])
    with mid:
        render_search_box()
        st.html('<p class="note" style="text-align:center">An AI model (Claude, by Anthropic) reads '
                "your question, so leave out names. This is a research prototype, not legal advice.</p>")
    st.html('<div class="try-label">Try an example question</div>')
    with st.container(key="examples", horizontal=True, horizontal_alignment="center"):
        for label, example in EXAMPLES.items():
            st.button(label, key=f"ex_{label}", icon=":material/chat:", help=example,
                      on_click=_submit_question, args=(example,))
    st.html('<div class="try-label">Or a ready-made set of labels, without the AI model</div>')
    with st.container(key="presets", horizontal=True, horizontal_alignment="center"):
        for label in PRESETS:
            st.button(label, key=f"pre_{label}", icon=":material/sell:",
                      on_click=_use_preset, args=(label,))
    st.html("""
        <ol class="steps">
          <li><span class="icon" aria-hidden="true">call_split</span><h2>Your question is split up</h2>
            <p>Into small parts that each say one legal thing, with labels for who, what and when.</p></li>
          <li><span class="icon" aria-hidden="true">join_inner</span><h2>The labels are compared</h2>
            <p>The law is labelled the same way. Shared labels raise the score, and rare ones count most.</p></li>
          <li><span class="icon" aria-hidden="true">hub</span><h2>Links lead to more articles</h2>
            <p>From the best matches, references and shared concepts point to related articles.</p></li>
        </ol>""")


def render_decomposition(atoms: list[dict]) -> None:
    with st.expander(f"How your question was read: {_parts(len(atoms))}", icon=":material/call_split:"):
        for atom in atoms:
            kind = "fact / requirement" if atom["condition_type"] == "pre_condition" else "consequence"
            st.html(f'<div class="atom-row">{_esc(atom["text"])} <span class="note">{kind}</span>'
                    f"<br>{_chips(atom)}</div>")
        st.markdown(INFO["decomposition"])


def _rarity(weight: float) -> str:
    if weight >= 2.5:
        return "rare label, counts heavily"
    if weight >= 1.2:
        return "fairly common label"
    return "very common label, counts little"


def _explain_match(part: dict, atom_id: str, pipe: dict, alpha: float) -> pd.Series:
    """Score one query part against one statement, keeping the match details."""
    candidate = pipe["df"][pipe["df"]["atom_id"] == atom_id]
    return classify_atom(
        part, candidate, weights=pipe["weights_idf"], sem_lookup=pipe["sem_lookup"],
        alpha=alpha,
    )["scores_by_atom"].iloc[0]


def render_why(explained: list[tuple[dict, pd.Series | None]], texts: pd.Series,
               pipe: dict, multi_atom: bool) -> None:
    """Explain a result's score: which labels matched, how, and which did not."""
    df = pipe["df"].set_index("atom_id")
    lines = []
    for i, (part, row) in enumerate(explained, start=1):
        title = (f"Part {i}: “{_esc(_short(part.get('text', ''), 90))}”" if multi_atom
                 else "Your labels")
        if row is None:
            lines.append(f'<div class="why-part"><b>{title}</b></div>'
                         '<div class="why-line">Not matched by any statement in this article.</div>')
            continue
        atom_id = row["atom_id"]
        lines.append(
            f'<div class="why-part"><b>{title}</b> → best statement '
            f'<b>{_esc(atom_id)}</b>, match {row["combined_score"]:.2f}</div>'
            f'<div class="why-line note"{_law_lang()}>“{_esc(_short(texts[atom_id], 140))}”</div>'
        )
        matched_q = set()
        for field, tag, weight in row["exact_matches"]:
            matched_q.add((field, tag))
            lines.append(f'<div class="why-line">✓ Same label · {FIELD_NAMES[field]}: '
                         f'<i>{_esc(tag)}</i> ({_rarity(weight)})</div>')
        for field, q_tag, c_tag, sim in row["semantic_matches"]:
            matched_q.add((field, q_tag))
            lines.append(f'<div class="why-line">≈ Similar label · {FIELD_NAMES[field]}: '
                         f'your <i>{_esc(q_tag)}</i> ~ the article\'s <i>{_esc(c_tag)}</i> '
                         f'({sim:.0%} similar, counts partly)</div>')
        missing = [(f, t) for f in LIST_FIELDS for t in part.get(f, []) if (f, t) not in matched_q]
        for field, tag in missing:
            lines.append(f'<div class="why-line">✗ No match · {FIELD_NAMES[field]}: '
                         f'<i>{_esc(tag)}</i> (lowers the score)</div>')
        own = sum(len(df.at[atom_id, f]) for f in LIST_FIELDS)
        extra = own - len(row["exact_matches"])
        if extra > 0:
            lines.append(f'<div class="why-line note">The statement has {extra} '
                         "other label(s) your question did not mention, which also lowers "
                         "the score a little.</div>")
    if multi_atom:
        lines.append('<div class="why-line note" style="margin-top:0.5rem">The article\'s '
                     f"match is the average of these {len(explained)} part score(s); unmatched "
                     "parts count as 0.</div>")
    st.html("".join(lines))


def _matched_labels(explained: list[tuple[dict, pd.Series | None]], limit: int = 5) -> str:
    """The labels behind a score as chips, the same ones first."""
    rows = [row for _, row in explained if row is not None]
    labels = list(dict.fromkeys(
        [f"✓ {tag}" for row in rows for _, tag, _ in row["exact_matches"]]
        + [f"≈ {tag}" for row in rows for _, _, tag, _ in row["semantic_matches"]]))
    chips = "".join(f'<span class="chip">{_esc(label)}</span>' for label in labels[:limit])
    more = len(labels) - limit
    return chips + (f' <span class="note">and {more} more</span>' if more > 0 else "")


def _law_texts(df: pd.DataFrame) -> pd.Series:
    """The statements by atom id, in the language chosen above the results."""
    return df.set_index("atom_id")["text_nl" if _law_lang() else "text"]


def _law_lang() -> str:
    """Tells screen readers to pronounce a statement as Dutch when it is."""
    return ' lang="nl"' if st.session_state.get("law_language") == "Nederlands" else ""


def render_results(ranking: pd.DataFrame, pipe: dict, multi_atom: bool, n: int,
                   parts: list[dict], alpha: float) -> None:
    score_col = "coverage" if multi_atom else "article_score"
    found = ranking[ranking[score_col] > 0]
    top = found.head(n)

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Best matching articles",
                info=(INFO["results_question"].format(n=len(parts)) if multi_atom
                      else INFO["results_labels"]))
        with st.container(horizontal=True, vertical_alignment="center",
                          horizontal_alignment="distribute"):
            st.html(f'<p class="note" role="status">{len(found)} of {len(ranking)} articles match. '
                    f"Showing the best {len(top)}.</p>", width="content")
            st.segmented_control("Language of the law text", ["English", "Nederlands"],
                                 default="English", required=True, key="law_language",
                                 label_visibility="collapsed", persist_state="session")
        texts = _law_texts(pipe["df"])
        for r in top.itertuples(index=False):
            best_atoms = r.best_atoms if multi_atom else {parts[0]["atom_id"]: r.best_atom}
            explained = [(part, _explain_match(part, best_atoms[part["atom_id"]], pipe, alpha)
                          if part["atom_id"] in best_atoms else None) for part in parts]
            score = getattr(r, score_col)
            if multi_atom:
                snippet = " … ".join(texts[a] for a in sorted(set(best_atoms.values()))[:2])
                covers = f'<span class="note">Covers {r.n_query_atoms_matched} of {_parts(len(parts))}:</span> '
            else:
                snippet = texts[r.best_atom]
                covers = ""
            with st.container(key=f"card_{r.article_id}"):
                st.html(
                    f'<div class="crumb" lang="nl">{_crumb(pipe["taxonomy"].get(r.article_id, {}))}</div>'
                    '<div class="result-head"><h3 class="result-title">'
                    f'<a href="{_esc(official_url(r.article_id))}" target="_blank" rel="noopener">'
                    f'<span lang="nl">Artikel {_esc(r.article_id)} BW</span> '
                    '<span class="icon" aria-hidden="true">open_in_new</span>'
                    '<span class="sr-only">(official text on wetten.overheid.nl, new tab)</span></a></h3>'
                    f'<div class="score"><b>{score:.2f}</b> match'
                    f'<span class="scorebar" aria-hidden="true"><span style="width:{100 * score:.0f}%">'
                    "</span></span></div></div>"
                    f'<div class="law"{_law_lang()}>{_esc(_short(snippet, 230))}</div>'
                    f"<div>{covers}{_matched_labels(explained)}</div>"
                )
                with st.expander("Why this score?", type="compact"):
                    render_why(explained, texts, pipe, multi_atom)
    with right, st.container(key="card_scores"):
        section("Score by article", info=INFO["chart"], small=True)
        render_score_chart(found.head(10), score_col, texts, multi_atom)


def render_score_chart(top: pd.DataFrame, score_col: str, texts: pd.Series,
                       multi_atom: bool) -> None:
    import plotly.graph_objects as go

    alt = "Match score of each article: " + ", ".join(
        f"{a} {v:.2f}" for a, v in zip(top["article_id"], top[score_col]))
    top = top.iloc[::-1]  # plotly draws bottom-up; best match on top
    hover = []
    for r in top.itertuples(index=False):
        atom = (sorted(r.best_atoms.values())[0] if r.best_atoms else "") if multi_atom else r.best_atom
        hover.append(_hover_text(texts.get(atom, "")))
    colors = [THEME.neutral] * (len(top) - 1) + [THEME.mark]

    fig = go.Figure(go.Bar(
        x=top[score_col], y=top["article_id"], orientation="h",
        marker=dict(color=colors, cornerradius=4),
        customdata=hover,
        hovertemplate="<b>%{y}</b>  match %{x:.2f}<br>%{customdata}<extra></extra>",
    ))
    best = top.iloc[-1]
    fig.add_annotation(x=best[score_col], y=best["article_id"], text=f"{best[score_col]:.2f}",
                       showarrow=False, xanchor="left", xshift=6, font=dict(color=THEME.ink))
    fig.update_layout(
        height=60 + 32 * len(top), bargap=0.45, margin=dict(l=0, r=30, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title=None, showgrid=True, gridcolor="rgba(128,128,128,0.15)",
                   zeroline=False, range=[0, max(1.0, float(top[score_col].max()) * 1.08)],
                   tickvals=[0, 0.25, 0.5, 0.75, 1.0], tickfont=dict(color=THEME.muted)),
        yaxis=dict(title=None, showgrid=False, tickfont=dict(color=THEME.ink)),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, alt=alt)


def _hover_text(text: str) -> str:
    """Plotly does not wrap hover text, so a long statement ran off the chart."""
    return "<br>".join(textwrap.wrap(_esc(_short(text, 160)), 48))


def _surfaced_links(result: dict, pipe: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The reference edges and shared-tag edges among the atoms the walk reached."""
    surfaced = {c["atom_id"] for c in result["chain"]}
    ref, tags = pipe["ref_edges"], pipe["edges_weighted"]
    if len(ref):
        ref = ref[ref["source"].isin(surfaced) & ref["target"].isin(result["articles_touched"])]
    if len(tags):
        tags = tags[tags["atom_a"].isin(surfaced) & tags["atom_b"].isin(surfaced)]
    return ref, tags


def _article_links(result: dict, pipe: dict) -> tuple[dict[tuple[str, str], list[str]],
                                                      dict[tuple[str, str], float]]:
    """The same links between articles instead of atoms.

    Returns ``{(citing, cited): [reference texts]}`` and ``{(article, article):
    summed strength}`` for shared concepts. Both can hold links within one
    article, and a pair can be in both.
    """
    ref, tags = _surfaced_links(result, pipe)
    ref_pairs: dict[tuple[str, str], list[str]] = {}
    for r in ref.itertuples():
        ref_pairs.setdefault((r.source.split("(")[0], r.target), []).append(r.ref_text)
    tag_pairs: dict[tuple[str, str], float] = {}
    for r in tags.itertuples():
        key = tuple(sorted([r.article_a, r.article_b]))
        tag_pairs[key] = tag_pairs.get(key, 0.0) + float(r.weighted_strength)
    return ref_pairs, tag_pairs


def _shared_only(pair: tuple[str, str], ref_pairs: dict) -> bool:
    """True for two different articles that no reference links: drawn as a dotted line."""
    u, v = pair
    return u != v and (u, v) not in ref_pairs and (v, u) not in ref_pairs


def render_connections(result: dict, ranking: pd.DataFrame, score_col: str, pipe: dict) -> None:
    """The graph in one of two layouts, and the same links as tables."""
    layout = st.session_state.get("graph_layout", "Focused")
    section("How the articles connect",
            "Every article the search reached, and the links between them.",
            info=INFO["graph_focused" if layout == "Focused" else "graph_network"])
    if len(result["articles_touched"]) < 2:
        st.info("Only one article was reached, so there is nothing to connect. Lower the minimum "
                "shared-label strength under **Search settings** to follow weaker links.",
                icon=":material/hub:")
        return
    st.segmented_control("Graph layout", ["Focused", "Network"], default="Focused", required=True,
                         key="graph_layout", label_visibility="collapsed")
    with st.container(key="card_graph"):
        if layout == "Focused":
            render_graph(result, ranking, score_col, pipe)
        else:
            render_subgraph_plot(result, pipe)
    render_link_tables(result, pipe)


def _show_graph(fig, result: dict, pos: dict, sizes: dict[str, float], height: int) -> None:
    """Add what both layouts share: names, legend, look, and words for screen readers."""
    import plotly.graph_objects as go

    for article, (x, y) in pos.items():  # on a background, so that no line runs through a name
        fig.add_annotation(x=x, y=y, text=article, showarrow=False, bgcolor=THEME.panel, borderpad=1,
                           yshift=-sizes[article] / 2 - 11, font=dict(size=13, color=THEME.ink))
    for name, kw in [
        ("Matched directly", dict(mode="markers", marker=dict(size=12, color=THEME.mark))),
        ("Reached via the graph", dict(mode="markers", marker=dict(size=12, color=THEME.neutral))),
        ("Explicit reference", dict(mode="lines", line=dict(color=THEME.second, width=2.5))),
        ("Shared concepts", dict(mode="lines", line=dict(color=THEME.neutral, dash="dot"))),
    ]:
        fig.add_trace(go.Scatter(x=[None], y=[None], name=name, **kw))
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center",
                    font=dict(color=THEME.ink)),
    )
    anchors = sorted(set(result["primary_matches"]["article_id"]))
    others = sorted(set(result["articles_touched"]) - set(anchors))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, alt=(
        f"Graph of linked articles. Matched directly: {', '.join(anchors)}. "
        f"Reached via the graph: {', '.join(others) or 'none'}. The links are listed below it."))


def render_graph(result: dict, ranking: pd.DataFrame, score_col: str, pipe: dict) -> None:
    import networkx as nx
    import plotly.graph_objects as go

    articles = result["articles_touched"]
    anchors = set(result["primary_matches"]["article_id"])
    scores = dict(zip(ranking["article_id"], ranking[score_col]))
    texts = _law_texts(pipe["df"])
    best_atom = {c["article_id"]: c["atom_id"] for c in reversed(result["chain"])}

    ref_pairs, tag_pairs = _article_links(result, pipe)

    G = nx.Graph()
    G.add_nodes_from(articles)
    G.add_edges_from(k for k in ref_pairs if k[0] != k[1])
    G.add_edges_from(k for k in tag_pairs if k[0] != k[1])

    shells = [sorted(anchors & set(articles)), sorted(set(articles) - anchors)]
    shells = [s for s in shells if s]
    # Turned a quarter step: in line, an arrow would run through the article between two others
    pos = (nx.shell_layout(G, shells, rotate=math.pi / (2 * len(shells[1]))) if len(shells) > 1
           else nx.spring_layout(G, seed=7))

    traces = []
    # Shared-tag edges: dotted, width by strength, drawn first so they sit underneath
    if tag_pairs:
        top_strength = max(tag_pairs.values())
        for (u, v), s in tag_pairs.items():
            if not _shared_only((u, v), ref_pairs):
                continue
            (x0, y0), (x1, y1) = pos[u], pos[v]
            traces.append(go.Scatter(
                x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                line=dict(color=THEME.neutral, dash="dot",
                          width=1 + 2.5 * s / top_strength),
            ))

    max_score = max([scores.get(a, 0.0) for a in articles] + [1e-9])
    node_x, node_y, sizes, colors, hovers = [], [], [], [], []
    for a in articles:
        x, y = pos[a]
        node_x.append(x)
        node_y.append(y)
        sizes.append(22 + 26 * scores.get(a, 0.0) / max_score)
        colors.append(THEME.mark if a in anchors else THEME.neutral)
        tax = pipe["taxonomy"].get(a, {})
        hovers.append(
            f"<b>Artikel {a}</b> · match {scores.get(a, 0.0):.2f}<br>"
            f"{_esc(tax.get('afdeling_name') or tax.get('titel_name') or '')}<br>"
            f"{_hover_text(texts.get(best_atom.get(a, ''), ''))}"
        )
    traces.append(go.Scatter(
        x=node_x, y=node_y, mode="markers",
        marker=dict(size=sizes, color=colors, opacity=1, line=dict(color=THEME.page, width=2)),
        customdata=hovers, hovertemplate="%{customdata}<extra></extra>", showlegend=False,
    ))

    fig = go.Figure(traces)
    # Reference edges as arrows (citing article -> cited article)
    for (u, v), refs in ref_pairs.items():
        if u == v:
            continue
        fig.add_annotation(
            x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1],
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.5,
            arrowcolor=THEME.second, standoff=16, startstandoff=14,
            hovertext=f"{u} cites {v}: " + "; ".join(sorted(set(refs))), text="",
        )
    fig.update_yaxes(scaleanchor="x")
    _show_graph(fig, result, pos, dict(zip(articles, sizes)), height=480)


def render_subgraph_plot(result: dict, pipe: dict) -> None:
    import plotly.graph_objects as go
    import networkx as nx

    articles = result["articles_touched"]
    anchor_articles = set(result["primary_matches"]["article_id"].tolist())

    # Build article-level graph
    G = nx.DiGraph()
    for a in articles:
        G.add_node(a, is_anchor=(a in anchor_articles))

    ref_pairs, tag_pairs = _article_links(result, pipe)

    # Layout
    for (u, v) in ref_pairs:
        if u in G and v in G:
            G.add_edge(u, v, kind="reference")
    for (u, v) in tag_pairs:
        if u in G and v in G and _shared_only((u, v), ref_pairs):
            G.add_edge(u, v, kind="shared")

    if G.number_of_edges() == 0:
        st.caption("No links between these articles at the current settings.")
        return

    pos = nx.spring_layout(G, seed=42, k=1.4 / max(1, len(articles) ** 0.5))

    # Edge traces (two, one per kind, so we can color them)
    ref_x, ref_y = [], []
    shared_x, shared_y = [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if data["kind"] == "reference":
            ref_x.extend([x0, x1, None])
            ref_y.extend([y0, y1, None])
        else:
            shared_x.extend([x0, x1, None])
            shared_y.extend([y0, y1, None])

    ref_trace = go.Scatter(
        x=ref_x, y=ref_y, mode="lines",
        line=dict(color=THEME.second, width=2.5),
        hoverinfo="skip", showlegend=False,
    )
    shared_trace = go.Scatter(
        x=shared_x, y=shared_y, mode="lines",
        line=dict(color=THEME.neutral, width=1.5, dash="dot"),
        hoverinfo="skip", showlegend=False,
    )

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_text.append(n)
        is_anchor = G.nodes[n]["is_anchor"]
        node_color.append(THEME.mark if is_anchor else THEME.neutral)
        node_size.append(38 if is_anchor else 28)

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers", text=node_text,
        marker=dict(
            color=node_color,
            size=node_size,
            opacity=1,
            line=dict(color=THEME.page, width=1.5),
        ),
        hoverinfo="text", showlegend=False,
    )

    _show_graph(go.Figure([shared_trace, ref_trace, node_trace]), result, pos,
                dict(zip(G.nodes(), node_size)), height=440)


def render_chain(result: dict, texts: pd.Series) -> None:
    section("Reasoning trail",
            "Where the walk through the graph started, and which link brought in each statement.",
            info=INFO["trail"])
    chain = result["chain"]
    if not chain:
        st.caption("No trail produced.")
        return

    def step_html(c: dict) -> str:
        kind = ("anchor" if c["edge_kind"] == "classifier"
                else "reference" if c["edge_kind"].startswith("reference") else "")
        score = f" · {c['score']:.2f}" if c.get("score") is not None else ""
        # The walk writes its reasons as "classifier rank 1" and "shares ['damage'] with ..."
        via = re.sub(r"[\[\]']", "", c["via"].replace("classifier rank", "match number"))
        return (f'<div class="step {kind}"><h4>{_esc(c["atom_id"])}{score}</h4>'
                f'<div class="law"{_law_lang()}>{_esc(_short(texts[c["atom_id"]], 170))}</div>'
                f'<div class="note">{_esc(via)}</div></div>')

    max_hop = max(c["hop"] for c in chain)
    cols = st.columns(max_hop + 1, gap="large")
    for hop, col in enumerate(cols):
        with col:
            st.subheader("Starting points" if hop == 0 else f"Step {hop}: linked statements",
                         anchor=False)
            steps = [c for c in chain if c["hop"] == hop]
            st.html("".join(step_html(c) for c in steps[:6]))
            if len(steps) > 6:
                with st.expander(f"Show {len(steps) - 6} more", type="compact"):
                    st.html("".join(step_html(c) for c in steps[6:]))


def render_link_tables(result: dict, pipe: dict) -> None:
    ref, tags = _surfaced_links(result, pipe)
    with st.expander("The same links as a list", icon=":material/table_rows:"):
        st.subheader("Explicit references", anchor=False)
        if len(ref):
            st.dataframe(ref[["source", "target", "ref_text"]], width="stretch", hide_index=True,
                         column_config={"source": "Statement", "target": "Refers to article",
                                        "ref_text": "In these words"})
        else:
            st.caption("None of these statements refers to another article shown here.")
        st.subheader("Shared concepts", anchor=False)
        if len(tags):
            st.dataframe(
                tags[["atom_a", "atom_b", "field", "shared", "weighted_strength"]]
                .assign(field=tags["field"].map(FIELD_NAMES))
                .sort_values("weighted_strength", ascending=False),
                width="stretch", hide_index=True,
                column_config={"atom_a": "Statement", "atom_b": "And statement",
                               "field": "Kind of label", "shared": "Shared labels",
                               "weighted_strength": st.column_config.NumberColumn(
                                   "Strength", format="%.1f")},
            )
        else:
            st.caption("No shared concepts among these statements.")


def main() -> None:
    if not _check_password():
        return
    submitted = st.session_state.get("submitted")
    render_top_bar()
    if submitted:
        # An example is often clicked halfway down the page: start the results at the top.
        # The number makes it run once per search, not on every rerun.
        with st.container(key="to_top"):
            st.html("<script>document.querySelector('[data-testid=stMain]').scrollTo(0, 0);"
                    f"// {st.session_state['n_searches']}</script>", unsafe_allow_javascript=True)
            if submitted["kind"] == "question":  # shown in the box, so only announced here
                st.html('<h1 class="sr-only">Search results</h1>')
        render_search_box()
    else:
        render_start_page()
    # After the page itself, so that is there while the model still loads
    pipe = load_pipeline()
    df = pipe["df"]
    params = render_sidebar(df, pipe["tags_by_field"])
    if not submitted:
        return

    query_atoms: list[dict] | None = None
    if submitted["kind"] == "question":
        _load_api_key()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.error(
                "No Anthropic API key found. Put it in `.streamlit/secrets.toml` as "
                '`ANTHROPIC_API_KEY = "sk-ant-..."` and restart the app, or set the '
                "ANTHROPIC_API_KEY environment variable in the terminal that runs "
                "Streamlit. **Search by label** in the sidebar works without a key."
            )
            return
        try:
            with st.spinner("Splitting your question into parts…", show_time=True):
                query_atoms = decompose_question(submitted["title"], pipe["tags_by_field"])
        except Exception as e:  # missing key, network, refusal: show, don't crash
            st.error(
                "The AI model could not read your question. Press Enter in the box to try again, "
                "or use **Search by label** in the sidebar, which works without it."
            )
            with st.expander("Technical details", type="compact"):
                st.code(f"{type(e).__name__}: {e}", language=None, wrap_lines=True)
            return
        if not query_atoms:
            st.warning("No legal statement was found in your question. Describe who did what, and "
                       "what you want to happen.")
            return
        query = _merge_query_atoms(query_atoms)
        # Let tags the corpus has never seen (e.g. "doctor") match similar
        # corpus tags (e.g. "care provider"); used by every step below.
        pipe = {**pipe, "sem_lookup": extend_semantic_lookup(
            pipe["sem_lookup"], query_atoms, pipe["vocab_embeddings"], pipe["model"],
        )}
        ranking = rank_articles_for_query_atoms(
            query_atoms, df, weights=pipe["weights_idf"],
            sem_lookup=pipe["sem_lookup"], alpha=params["alpha"],
        )
        score_col = "coverage"
    else:
        query = submitted["query"]
        ranking = classify_atom(
            query, df, weights=pipe["weights_idf"], sem_lookup=pipe["sem_lookup"],
            alpha=params["alpha"],
        )["article_ranking"]
        score_col = "article_score"

    if query_atoms is not None:
        render_decomposition(query_atoms)
    else:
        st.html(f'<h1 class="query-title">{_esc(submitted["title"])}</h1><div>{_chips(query)}</div>')
    if not (ranking[score_col] > 0).any():
        st.info("No article shares a label with your search. Describe who did what and what went "
                "wrong, or pick labels under **Search by label** in the sidebar.",
                icon=":material/search_off:")
        return

    with st.spinner("Following the links between articles…"):
        result = chained_reasoning(
            query, df, pipe["ref_edges"], pipe["edges_weighted"],
            weights=pipe["weights_idf"],
            alpha=params["alpha"], top_k=params["top_k"], max_hops=params["max_hops"],
            min_edge_strength=params["min_edge_strength"], max_expansions_per_atom=4,
            sem_lookup=pipe["sem_lookup"],
        )
    articles, connections, trail = st.tabs([
        ":material/article: Articles", ":material/hub: Connections", ":material/route: Reasoning trail"])
    with articles:
        render_results(ranking, pipe, multi_atom=query_atoms is not None, n=params["n_results"],
                       parts=query_atoms if query_atoms else [query], alpha=params["alpha"])
    with connections:
        render_connections(result, ranking, score_col, pipe)
    with trail:
        render_chain(result, _law_texts(df))


if __name__ == "__main__":
    main()

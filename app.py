import html
import json
import os
import re
import time
from datetime import datetime
from urllib.parse import urlsplit
import streamlit as st
from dotenv import load_dotenv

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · Deep Research Notebook",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load .env locally and sync Streamlit Cloud secrets into os.environ before importing agents
load_dotenv()
for _key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"):
    if not os.getenv(_key):
        try:
            if _key in st.secrets:
                os.environ[_key] = str(st.secrets[_key])
        except Exception:
            pass

if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

_missing_keys = []
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    _missing_keys.append("GEMINI_API_KEY")
if not os.getenv("TAVILY_API_KEY"):
    _missing_keys.append("TAVILY_API_KEY")

if _missing_keys:
    st.error(
        f"Missing API key(s): {', '.join(_missing_keys)}. "
        "On Streamlit Cloud, add them in **Manage app → Settings → Secrets** "
        "(or in your local `.env` file)."
    )
    st.stop()

from agents import build_reader_agent, build_search_agent, critic_chain, writer_chain

HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".research_history.json")

# ── Custom CSS (ChatGPT Deep Research / Gemini NotebookLM style) ─────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #0b0e14;
    --sidebar-bg: #11151e;
    --surface: #151a24;
    --surface-2: #1b2230;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.14);
    --accent: #7aa2f7;
    --accent-teal: #4fd1c5;
    --accent-soft: rgba(122, 162, 247, 0.14);
    --green: #4ade80;
    --green-soft: rgba(74, 222, 128, 0.12);
    --text: #e6e9ef;
    --muted: #9aa4b2;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--bg);
    background-image:
        radial-gradient(ellipse 65% 40% at 50% -10%, rgba(122, 162, 247, 0.10) 0%, transparent 65%);
}

section[data-testid="stSidebar"] {
    background: var(--sidebar-bg);
    border-right: 1px solid var(--border);
}

#MainMenu, footer { visibility: hidden; }
.block-container {
    padding: 1.5rem 2.2rem 3.5rem;
    max-width: 1380px;
}

/* ── Header ── */
.nb-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.1rem;
}
.nb-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.nb-logo {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #7aa2f7 0%, #4fd1c5 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.05rem;
    color: #0b0e14;
    font-weight: 700;
}
.nb-title {
    font-size: 1.25rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #f3f5f9;
}
.nb-subtitle {
    font-size: 0.8rem;
    color: var(--muted);
}

/* ── Empty-state Hero ── */
.empty-hero {
    text-align: center;
    padding: 2.5rem 1rem 1.25rem;
    max-width: 720px;
    margin: 0 auto;
}
.empty-hero h1 {
    font-size: clamp(1.9rem, 3.5vw, 2.7rem);
    font-weight: 600;
    letter-spacing: -0.03em;
    margin-bottom: 0.5rem;
    background: linear-gradient(135deg, #f3f5f9 25%, #7aa2f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.empty-hero p {
    color: var(--muted);
    font-size: 0.96rem;
    line-height: 1.6;
}

/* ── Inputs & Buttons ── */
.stTextInput > div > div > input {
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-size: 0.96rem !important;
    padding: 0.78rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(122, 162, 247, 0.18) !important;
}

div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #7aa2f7 0%, #5c8df6 100%) !important;
    color: #0b0e14 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.72rem 1.2rem !important;
    transition: transform 0.15s ease, filter 0.15s ease !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    filter: brightness(1.06);
    transform: translateY(-1px);
}

div[data-testid="stButton"] > button[kind="secondary"] {
    background: var(--surface) !important;
    color: #cdd5e0 !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    padding: 0.45rem 0.75rem !important;
    text-align: left !important;
}
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    border-color: rgba(122, 162, 247, 0.45) !important;
    background: var(--surface-2) !important;
    color: #ffffff !important;
}

/* ── Horizontal Stepper ── */
.stepper-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
    margin: 0.9rem 0 1.3rem;
}
.step-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.72rem 0.9rem;
}
.step-pill.running {
    background: var(--accent-soft);
    border-color: rgba(122, 162, 247, 0.45);
}
.step-pill.done {
    background: var(--green-soft);
    border-color: rgba(74, 222, 128, 0.35);
}
.step-pill.error {
    background: rgba(248, 113, 113, 0.12);
    border-color: rgba(248, 113, 113, 0.45);
}
.step-pill-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.2rem;
}
.step-pill-sub {
    font-size: 0.72rem;
    color: var(--muted);
}
.badge-wait { color: #717b8a; font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }
.badge-run  { color: var(--accent); font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }
.badge-done { color: var(--green); font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }
.badge-err  { color: #f87171; font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }

/* ── Report Header & Metrics ── */
.report-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 0.25rem 0 1rem;
}
.meta-chip {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.28rem 0.78rem;
    font-size: 0.76rem;
    color: #cbd5e1;
    font-family: 'JetBrains Mono', monospace;
}
.meta-chip.score { border-color: rgba(74, 222, 128, 0.35); color: var(--green); }
.meta-chip.time  { border-color: rgba(122, 162, 247, 0.35); color: var(--accent); }

/* ── Source Cards & Raw Boxes ── */
.source-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.78rem 0.95rem;
    margin-bottom: 0.55rem;
}
.source-card-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 0.22rem;
}
.source-card a {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--accent);
    text-decoration: none;
    word-break: break-all;
}
.source-card a:hover {
    text-decoration: underline;
    color: var(--accent-teal);
}

.raw-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    line-height: 1.65;
    color: #cbd5e1;
    white-space: pre-wrap;
    max-height: 520px;
    overflow-y: auto;
}
.raw-box a {
    color: var(--accent);
    text-decoration: underline;
    word-break: break-all;
}
.raw-box a:hover {
    color: var(--accent-teal);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.2rem;
}
.stTabs [data-baseweb="tab"] {
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--muted);
    border-radius: 8px;
    padding: 0.42rem 0.75rem;
}
.stTabs [aria-selected="true"] {
    color: #ffffff !important;
    background: var(--accent-soft) !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ── Constants ────────────────────────────────────────────────────────────────
STEPS = [
    ("01", "search", "Search", "Tavily web discovery"),
    ("02", "reader", "Read", "Deep source scraping"),
    ("03", "writer", "Synthesize", "Structured report"),
    ("04", "critic", "Critique", "Quality & accuracy"),
]

EXAMPLES = [
    "LLM agents in software engineering 2026",
    "CRISPR gene editing breakthroughs",
    "Nuclear fusion commercialization progress",
]

_URL_RE = re.compile(r'https?://[^\s<>"\']+')


# ── History Persistence Helpers ──────────────────────────────────────────────
def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(history: list[dict]) -> None:
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history[-50:], f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ── Safe Formatting & URL Helpers ────────────────────────────────────────────
def format_ui_text(value) -> str:
    """Safely format str, list, dict, None, or other values for UI display."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [format_ui_text(item) for item in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        return "\n".join(f"{k}: {format_ui_text(v)}" for k, v in value.items())
    return str(value)


def _is_valid_http_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def linkify_safe_html(value) -> str:
    """Escape text once and convert valid HTTP/HTTPS URLs into safe anchor tags."""
    text = format_ui_text(value)
    if not text:
        return ""

    out = []
    last_idx = 0
    for match in _URL_RE.finditer(text):
        start, end = match.span()
        out.append(html.escape(text[last_idx:start]))

        raw_url = match.group(0)
        clean_url = raw_url.rstrip(".,;:!?)]}\"'>")
        trailing = raw_url[len(clean_url):]

        if clean_url and _is_valid_http_url(clean_url):
            escaped_href = html.escape(clean_url, quote=True)
            escaped_label = html.escape(clean_url)
            out.append(
                f'<a href="{escaped_href}" target="_blank" rel="noopener noreferrer">{escaped_label}</a>'
            )
            if trailing:
                out.append(html.escape(trailing))
        else:
            out.append(html.escape(raw_url))

        last_idx = end

    out.append(html.escape(text[last_idx:]))
    return "".join(out)


def extract_sources_from_messages(messages, fallback_text=None) -> list[dict]:
    """Extract (title, url) pairs from web_search ToolMessages, preserving exact HTTP/HTTPS URLs."""
    texts = []
    for msg in messages or []:
        msg_type = getattr(msg, "type", "")
        msg_name = getattr(msg, "name", "")
        if msg_type == "tool" or msg_name == "web_search":
            content = format_ui_text(getattr(msg, "content", ""))
            if content:
                texts.append(content)

    if not texts and fallback_text is not None:
        fallback = format_ui_text(fallback_text)
        if fallback:
            texts.append(fallback)

    sources = []
    seen_urls = set()
    for block_text in texts:
        entries = re.split(r"\n-{3,}\n", block_text)
        matched_structured = False
        for entry in entries:
            title_m = re.search(r"(?im)^Title:\s*(.+)$", entry)
            url_m = re.search(r"(?im)^URL:\s*(.*)$", entry)
            if title_m or url_m:
                matched_structured = True
                title = title_m.group(1).strip() if title_m else "Source"
                raw_url = url_m.group(1).strip() if url_m else ""
                clean_url = raw_url.rstrip(".,;:!?)]}\"'>") if raw_url else ""
                valid_url = clean_url if _is_valid_http_url(clean_url) else None
                key = valid_url or f"missing::{title}"
                if key not in seen_urls:
                    seen_urls.add(key)
                    sources.append({"title": title, "url": valid_url})

        if not matched_structured:
            for m in _URL_RE.finditer(block_text):
                clean_url = m.group(0).rstrip(".,;:!?)]}\"'>")
                if _is_valid_http_url(clean_url) and clean_url not in seen_urls:
                    seen_urls.add(clean_url)
                    sources.append({"title": clean_url, "url": clean_url})

    return sources


def render_verified_sources_html(sources: list[dict]) -> str:
    """Render verified HTTP/HTTPS source links as Notebook-style source cards."""
    if not sources:
        return '<div class="source-card"><div class="source-card-title">Source URL unavailable</div></div>'

    cards = []
    for idx, src in enumerate(sources, 1):
        title = html.escape(format_ui_text(src.get("title") or f"Source {idx}"))
        url = src.get("url")
        if isinstance(url, str) and _is_valid_http_url(url):
            esc_href = html.escape(url, quote=True)
            esc_label = html.escape(url)
            link_html = f'<a href="{esc_href}" target="_blank" rel="noopener noreferrer">{esc_label}</a>'
        else:
            link_html = '<span style="font-size:0.76rem;color:#9aa4b2;">Source URL unavailable</span>'
        cards.append(
            f'<div class="source-card">'
            f'<div class="source-card-title">{idx}. {title}</div>'
            f'{link_html}'
            f'</div>'
        )
    return "".join(cards)


def extract_critic_score(critic_text) -> str:
    text = format_ui_text(critic_text)
    match = re.search(r"Score:\s*([0-9]+(?:\.[0-9]+)?\s*/\s*10)", text, re.IGNORECASE)
    return match.group(1).replace(" ", "") if match else "N/A"


def render_stepper(container, states: dict, times: dict) -> None:
    """Render a compact 4-step horizontal progress bar."""
    meta = {
        "waiting": ("WAIT", "badge-wait", ""),
        "running": ("● RUN", "badge-run", "running"),
        "done": ("✓ DONE", "badge-done", "done"),
        "error": ("✕ ERR", "badge-err", "error"),
    }
    pills = []
    for num, key, title, desc in STEPS:
        st_name = states.get(key, "waiting")
        label, b_cls, card_cls = meta.get(st_name, ("", "", ""))
        elapsed = f" {times[key]:.1f}s" if key in times and st_name == "done" else ""
        pills.append(
            f'<div class="step-pill {card_cls}">'
            f'<div class="step-pill-top"><span>{num} · {title}</span>'
            f'<span class="{b_cls}">{label}{elapsed}</span></div>'
            f'<div class="step-pill-sub">{desc}</div>'
            f'</div>'
        )
    container.markdown(f'<div class="stepper-grid">{"".join(pills)}</div>', unsafe_allow_html=True)


def set_example_topic(example: str) -> None:
    st.session_state.topic_input = example


def start_new_research() -> None:
    st.session_state.topic_input = ""
    st.session_state.results = {}
    st.session_state.last_topic = ""
    st.session_state.total_time = None
    st.session_state.step_states = {k: "waiting" for _, k, _, _ in STEPS}
    st.session_state.step_times = {}


# ── Session State Init ───────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = load_history()
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""
if "step_states" not in st.session_state:
    st.session_state.step_states = {k: "waiting" for _, k, _, _ in STEPS}
if "step_times" not in st.session_state:
    st.session_state.step_times = {}
if "results" not in st.session_state:
    st.session_state.results = {}
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""
if "total_time" not in st.session_state:
    st.session_state.total_time = None


# ── Sidebar: Research History Session ────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 ResearchMind")
    st.button("＋ New Research", type="primary", use_container_width=True, on_click=start_new_research)
    st.divider()
    st.caption("HISTORY")

    if not st.session_state.history:
        st.caption("Your previous research topics will be saved here.")
    else:
        filter_q = st.text_input("Filter history", placeholder="Search past topics...", label_visibility="collapsed")
        items = list(enumerate(st.session_state.history))
        for orig_idx, item in reversed(items):
            t_label = item.get("topic", "Untitled")
            if filter_q.strip() and filter_q.strip().lower() not in t_label.lower():
                continue
            ts = item.get("timestamp", "")
            score = extract_critic_score(item.get("results", {}).get("critic", ""))
            btn_label = f"{t_label[:34]}{'…' if len(t_label) > 34 else ''}"
            c_btn, c_del = st.columns([5, 1])
            if c_btn.button(btn_label, key=f"hist_{orig_idx}", use_container_width=True, help=f"{t_label} ({ts} · {score})"):
                st.session_state.results = item["results"]
                st.session_state.last_topic = t_label
                st.session_state.total_time = item.get("total_time")
                st.session_state.step_states = {k: "done" for _, k, _, _ in STEPS}
                st.session_state.step_times = item.get("step_times", {})
                st.rerun()
            if c_del.button("✕", key=f"del_{orig_idx}", help="Delete from history"):
                st.session_state.history.pop(orig_idx)
                save_history(st.session_state.history)
                st.rerun()

        st.divider()
        if st.button("Clear All History", use_container_width=True):
            st.session_state.history = []
            save_history([])
            start_new_research()
            st.rerun()


# ── Top Bar ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="nb-header">
        <div class="nb-brand">
            <div class="nb-logo">R</div>
            <div>
                <div class="nb-title">ResearchMind</div>
                <div class="nb-subtitle">Deep Research Notebook · Search, Read, Synthesize, Critique</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.results:
    st.markdown(
        """
        <div class="empty-hero">
            <h1>What would you like to research?</h1>
            <p>
                Ask any question or enter a topic. Four specialized agents will gather web sources,
                scrape primary pages, synthesize a structured report, and review its quality.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Prompt Bar ───────────────────────────────────────────────────────────────
p_col, b_col = st.columns([5.5, 1.3])
with p_col:
    topic = st.text_input(
        "Research Topic",
        placeholder="Ask a deep research question, e.g. Impact of AI agents on software engineering in 2026",
        key="topic_input",
        label_visibility="collapsed",
    )
with b_col:
    run_clicked = st.button("Start Research →", type="primary", use_container_width=True)

if not st.session_state.results:
    ex_cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        ex_cols[i].button(
            f"↗ {ex}",
            key=f"ex_{i}",
            type="secondary",
            use_container_width=True,
            on_click=set_example_topic,
            args=(ex,),
        )

stepper_placeholder = st.empty()
if st.session_state.results or any(v != "waiting" for v in st.session_state.step_states.values()):
    render_stepper(stepper_placeholder, st.session_state.step_states, st.session_state.step_times)


# ── Pipeline Execution ───────────────────────────────────────────────────────
if run_clicked:
    clean_topic = topic.strip()
    if not clean_topic:
        st.warning("Please enter a research topic first.")
    else:
        states = {k: "waiting" for _, k, _, _ in STEPS}
        times = {}
        results = {}
        pipeline_start = time.perf_counter()

        try:
            # Step 1: Search
            states["search"] = "running"
            render_stepper(stepper_placeholder, states, times)
            t0 = time.perf_counter()
            search_agent = build_search_agent()
            sr = search_agent.invoke(
                {"messages": [("user", f"Find recent, reliable and detailed information about: {clean_topic}")]}
            )
            results["search"] = sr["messages"][-1].content
            results["sources"] = extract_sources_from_messages(sr.get("messages", []), results["search"])
            times["search"] = time.perf_counter() - t0
            states["search"] = "done"

            # Step 2: Reader
            states["reader"] = "running"
            render_stepper(stepper_placeholder, states, times)
            t0 = time.perf_counter()
            reader_agent = build_reader_agent()
            search_text_for_reader = format_ui_text(results["search"])
            rr = reader_agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results about '{clean_topic}', "
                            f"pick the most relevant URL and scrape it for deeper content.\n\n"
                            f"Search Results:\n{search_text_for_reader[:800]}",
                        )
                    ]
                }
            )
            results["reader"] = rr["messages"][-1].content
            times["reader"] = time.perf_counter() - t0
            states["reader"] = "done"

            # Step 3: Writer
            states["writer"] = "running"
            render_stepper(stepper_placeholder, states, times)
            t0 = time.perf_counter()
            sources_lines = "\n".join(
                f"- {s['title']}: {s['url'] or 'Source URL unavailable'}"
                for s in results.get("sources", [])
            )
            research_combined = (
                f"SEARCH RESULTS:\n{format_ui_text(results['search'])}\n\n"
                f"VERIFIED SOURCE URLS:\n{sources_lines}\n\n"
                f"DETAILED SCRAPED CONTENT:\n{format_ui_text(results['reader'])}"
            )
            results["writer"] = writer_chain.invoke(
                {"topic": clean_topic, "research": research_combined}
            )
            times["writer"] = time.perf_counter() - t0
            states["writer"] = "done"

            # Step 4: Critic
            states["critic"] = "running"
            render_stepper(stepper_placeholder, states, times)
            t0 = time.perf_counter()
            results["critic"] = critic_chain.invoke({"report": results["writer"]})
            times["critic"] = time.perf_counter() - t0
            states["critic"] = "done"
            render_stepper(stepper_placeholder, states, times)

            total_elapsed = time.perf_counter() - pipeline_start
            st.session_state.step_states = states
            st.session_state.step_times = times
            st.session_state.results = results
            st.session_state.last_topic = clean_topic
            st.session_state.total_time = total_elapsed
            st.session_state.history.append(
                {
                    "topic": clean_topic,
                    "timestamp": datetime.now().strftime("%b %d, %H:%M"),
                    "results": results,
                    "step_times": times,
                    "total_time": total_elapsed,
                }
            )
            save_history(st.session_state.history)
            st.rerun()

        except Exception as exc:
            for _, k, _, _ in STEPS:
                if states[k] == "running":
                    states[k] = "error"
            render_stepper(stepper_placeholder, states, times)
            st.error(f"Pipeline stopped due to an error: {exc}")


# ── Notebook Split-View Workspace ────────────────────────────────────────────
r = st.session_state.results
if r:
    report_text = format_ui_text(r.get("writer"))
    critic_text = format_ui_text(r.get("critic"))
    sources_list = r.get("sources") or extract_sources_from_messages([], r.get("search"))
    word_count = len(report_text.split())
    score_str = extract_critic_score(critic_text)
    total_t = st.session_state.total_time
    time_str = f"{total_t:.1f}s" if total_t is not None else "—"

    st.markdown(
        f"""
        <div class="report-meta">
            <span class="meta-chip">Topic: {html.escape(st.session_state.last_topic)}</span>
            <span class="meta-chip score">Critic: {html.escape(score_str)}</span>
            <span class="meta-chip">{word_count:,} words</span>
            <span class="meta-chip">{len(sources_list)} sources</span>
            <span class="meta-chip time">{time_str}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_report, col_notebook = st.columns([7, 5], gap="large")

    with col_report:
        with st.container(border=True):
            st.markdown(report_text)
        safe_slug = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", st.session_state.last_topic)[:40].strip("_").lower()
            or "report"
        )
        st.download_button(
            label="⬇ Export Report (.md)",
            data=report_text,
            file_name=f"{safe_slug}_report.md",
            mime="text/markdown",
        )

    with col_notebook:
        tab_sources, tab_critic, tab_search, tab_scraped = st.tabs(
            ["🔗 Sources", "🧐 Critic", "🔍 Search", "📰 Scraped"]
        )

        with tab_sources:
            st.markdown(render_verified_sources_html(sources_list), unsafe_allow_html=True)

        with tab_critic:
            with st.container(border=True):
                st.markdown(critic_text)

        with tab_search:
            st.markdown(
                f'<div class="raw-box">{linkify_safe_html(r.get("search"))}</div>',
                unsafe_allow_html=True,
            )

        with tab_scraped:
            st.markdown(
                f'<div class="raw-box">{linkify_safe_html(r.get("reader"))}</div>',
                unsafe_allow_html=True,
            )

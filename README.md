# 🧠 ResearchMind — Multi-Agent Deep Research Assistant

> 🚀 **Live Deployed App:** https://richebiswas-multi-agent-research-system-app-u0ny4q.streamlit.app/  
> 🎥 **Video Demo:** https://www.youtube.com/watch?v=-4PAGyB6LAA

An autonomous **4-stage multi-agent research pipeline** built with **LangChain**, **Google Gemini (`gemini-3.5-flash-lite`)**, **Tavily Search**, and a **NotebookLM / ChatGPT Deep Research-inspired Streamlit UI**.

Given any topic, four specialized AI agents and chains collaborate sequentially—discovering live web sources, scraping primary content, synthesizing a structured report, and critiquing its own output—while preserving verified source URLs and persisting research sessions locally.

---

## ✨ Key Features

- **Autonomous 4-Stage Agent Pipeline**:
  1. **Search Agent** (`web_search` tool via Tavily) — discovers recent, relevant web sources with titles, URLs, and snippets.
  2. **Reader Agent** (`scrape_url` tool via `requests` + `BeautifulSoup`) — selects the most relevant URL and extracts clean article text (stripping `script`, `style`, `nav`, and `footer`).
  3. **Writer Chain** (`ChatPromptTemplate | llm | StrOutputParser`) — synthesizes search results, verified URLs, and scraped content into a structured report (`Introduction`, `Key Findings`, `Conclusion`, `Sources`).
  4. **Critic Chain** (`ChatPromptTemplate | llm | StrOutputParser`) — evaluates the report with a `Score: X/10`, strengths, areas to improve, and a one-line verdict.
- **NotebookLM-Style Split-View UI (`app.py`)**:
  - **Live 4-Step Progress Stepper** showing real-time execution status and per-stage latency.
  - **Left Pane**: Editorial report view with word count, runtime, critic score badge, and one-click `.md` export.
  - **Right Pane**: Tabbed notebook inspector for **Verified Sources**, **Critic Review**, **Raw Search**, and **Scraped Content**.
- **Persistent Session History**: Completed research runs are saved to `.research_history.json` with timestamps, filterable search, one-click restore, and deletion.
- **Safe URL Attribution & XSS Protection**: Extracts exact `http`/`https` URLs directly from `web_search` `ToolMessage`s, validates them with `urlsplit`, escapes all HTML once, and opens external sources safely with `target="_blank" rel="noopener noreferrer"`.

---

## 🏗️ System Architecture & Component Connections

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (app.py · Streamlit)"]
        Prompt["Prompt Bar & Example Topics"]
        Stepper["Live 4-Step Progress Stepper"]
        ReportPane["Report Pane + Markdown Export"]
        NotebookPane["Notebook Tabs: Sources · Critic · Search · Scraped"]
        HistoryStore[(".research_history.json<br/>Persistent Session History")]
    end

    subgraph Orchestration["Orchestration Layer (pipeline.py / app.py)"]
        Run["Sequential Research Pipeline"]
    end

    subgraph Agents["Agent & Chain Layer (agents.py)"]
        LLM["ChatGoogleGenerativeAI<br/>model='gemini-3.5-flash-lite', temp=0"]
        SearchAgent["build_search_agent()<br/>create_agent(llm, [web_search])"]
        ReaderAgent["build_reader_agent()<br/>create_agent(llm, [scrape_url])"]
        WriterChain["writer_chain<br/>writer_prompt | llm | StrOutputParser()"]
        CriticChain["critic_chain<br/>critic_prompt | llm | StrOutputParser()"]
    end

    subgraph Tools["Tool & External API Layer (tools.py)"]
        WebSearch["@tool web_search(query)<br/>TavilyClient.search(max_results=5)"]
        ScrapeURL["@tool scrape_url(url)<br/>requests.get + BeautifulSoup"]
    end

    Prompt --> Run
    Run --> Stepper
    Run -->|"1. Topic query"| SearchAgent
    SearchAgent <-->|"Tool call & ToolMessage"| WebSearch
    SearchAgent -->|"Search summary + ToolMessage URLs"| ReaderAgent
    ReaderAgent <-->|"Tool call & ToolMessage"| ScrapeURL
    SearchAgent -->|"Verified URLs + Search results"| WriterChain
    ReaderAgent -->|"Scraped article text"| WriterChain
    WriterChain -->|"Drafted Markdown report"| CriticChain

    LLM -.->|"Powers"| SearchAgent
    LLM -.->|"Powers"| ReaderAgent
    LLM -.->|"Powers"| WriterChain
    LLM -.->|"Powers"| CriticChain

    WriterChain --> ReportPane
    CriticChain --> NotebookPane
    SearchAgent --> NotebookPane
    ReaderAgent --> NotebookPane
    Run <-->|"Load / Save runs"| HistoryStore
```

### How the Components Connect

| File | Responsibility | Connects To |
| :--- | :--- | :--- |
| **`tools.py`** | Defines `@tool web_search` (Tavily API, top 5 results) and `@tool scrape_url` (`requests` + `BeautifulSoup` text extraction up to 3,000 chars). | Imported by `agents.py` and bound to the Search and Reader agents. |
| **`agents.py`** | Configures the shared `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`, `temperature=0`), builds `build_search_agent()` and `build_reader_agent()`, and defines LCEL chains `writer_chain` and `critic_chain`. | Imports tools from `tools.py`; imported by both `pipeline.py` and `app.py`. |
| **`pipeline.py`** | Provides `run_research_pipeline(topic: str) -> dict` for CLI/headless execution across all 4 stages. | Imports agents and chains from `agents.py`. |
| **`app.py`** | Streamlit frontend with live stepper, Notebook split-view, `extract_sources_from_messages()`, `linkify_safe_html()`, and `.research_history.json` persistence. | Imports agents and chains from `agents.py`; reads/writes `.research_history.json`. |

---

## 📁 Project Structure

```text
Multi-Agent Research Assistant/
├── app.py                  # Streamlit NotebookLM-style UI & persistent history
├── pipeline.py             # CLI / programmatic 4-step pipeline runner
├── agents.py               # Gemini LLM config, Search/Reader agents, Writer/Critic chains
├── tools.py                # LangChain @tool wrappers for Tavily search & BeautifulSoup scraping
├── requirements.txt        # Python dependencies
├── .env                    # API keys (GOOGLE_API_KEY, TAVILY_API_KEY) — not committed
└── .research_history.json  # Auto-generated local session history (runtime)
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- A **Google Gemini API key** (`GOOGLE_API_KEY`)
- A **Tavily API key** (`TAVILY_API_KEY`)

### 2. Installation
```bash
git clone <your-repo-url>
cd "Multi-Agent Research Assistant"
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install streamlit
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_google_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

### 4. Run the Application
**Streamlit Web App (Recommended):**
```bash
streamlit run app.py
```

**CLI Pipeline:**
```bash
python pipeline.py
```

---

## 🛠️ Tech Stack

- **LLM & Orchestration**: LangChain (`create_agent`, LCEL `ChatPromptTemplate`, `StrOutputParser`), Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`)
- **Search & Scraping**: Tavily Python SDK (`tavily-python`), `requests`, `beautifulsoup4`
- **Frontend**: Streamlit with custom CSS, HTML-escaped linkification, and local JSON session persistence

# 🎬 Cinephile Companion: Agentic AI Movie Night Curator

A multi-agent system built with **CrewAI** that takes highly abstract, vibe-based user prompts (e.g., *"a fast-paced comedy with the chaotic energy of peak Vadivelu, but in a thriller setting"*) and handles everything from deep semantic narrative profiling to real-time streaming availability lookups and pre-show content curation.

Powered by **Google AI Studio** using **Gemini 3.5 Flash** for deep contextual reasoning and **Gemini 3.1 Flash-Lite** for high-speed tool execution.

---

## 🤖 The Multi-Agent Architecture

| # | Agent | Model | Role |
|---|---|---|---|
| 1 | **Taste Profiler** | Gemini 3.5 Flash | Translates human vibes, regional tropes, and abstract moods into concrete structural narrative markers (Cinematic DNA). |
| 2 | **Deep Searcher** | Gemini 3.5 Flash | Uses native Google Search grounding to scan reviews, discussions, and databases to discover the top 3 matching real-world movies. |
| 3 | **Availability Tracker** | Gemini 3.1 Flash-Lite | Dynamically tracks real-time data to find exactly where those 3 movies are streaming in India (Netflix, Prime Video, Hotstar, Zee5, etc.). |
| 4 | **Pre-Show Curator** | Gemini 3.1 Flash-Lite | Compiles a short, high-energy YouTube playlist (trailers, behind-the-scenes, classic comedy clips) to stream while you get your snacks settled. |
| 5 | **Upcoming Films Scout** | Gemini 3.5 Flash | Scans Variety, Deadline, and IMDb to surface 3-5 upcoming/announced releases in the next 6 months that match the user's cinematic DNA. |
| 6 | **Theatre Now Playing Scout** | Gemini 3.1 Flash-Lite | Checks BookMyShow, PVR, INOX, and Cinepolis in real-time to list which of the recommended films are currently in theatres and surfaces additional vibe-matching titles on the big screen right now. |

> Agents run **sequentially** — each one receives the context output of the previous agent before executing its own task.

---

## 📁 Project Structure

```
Cinephile Companion/
├── app.py          # Streamlit web application (browser UI)
├── crew.py         # CLI runner (terminal mode)
├── .env            # Your secrets — never commit this file
├── .gitignore      # Ensures .env and .venv are excluded from git
└── readme.md
```

---

## ⚙️ Project Setup

### Step 1 — Clone / navigate to the project

```bash
cd "Cinephile Companion"
```

### Step 2 — Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

### Step 3 — Install dependencies

```bash
pip install crewai crewai-tools google-genai langchain-google-vertexai streamlit python-dotenv
```

---

## 📦 Detailed Requirements

> Tested with **Python 3.13**. All packages below are installed automatically when you run the `pip install` command above; the versions listed are the ones used during development.

### Core Framework

| Package | Version | Purpose |
|---|---|---|
| `crewai` | `1.14.7` | Multi-agent orchestration framework — defines Agents, Tasks, Crews, and the sequential execution pipeline. |
| `crewai-tools` | `1.14.7` | Companion toolset for CrewAI — provides search, scraping, and file tools that agents can invoke at runtime. |

### AI / LLM Layer

| Package | Version | Purpose |
|---|---|---|
| `google-genai` | `2.9.0` | Official Google Generative AI SDK — connects to Gemini models via Google AI Studio. |
| `langchain-google-vertexai` | `3.2.4` | LangChain integration for Google Vertex AI — used internally by CrewAI for LLM routing and tool-calling. |

### Web Interface

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | `1.58.0` | Python-native web UI framework — powers the browser dashboard in `app.py`. |

### Utilities

| Package | Version | Purpose |
|---|---|---|
| `python-dotenv` | `1.2.2` | Loads environment variables from `.env` into `os.environ` — used by `crew.py` for CLI key management. |

### Key Transitive Dependencies (auto-installed by CrewAI)

| Package | Purpose |
|---|---|
| `openai` | LLM provider abstraction layer used internally by CrewAI's LLM wrapper. |
| `pydantic` | Data validation and settings management across agents and tasks. |
| `instructor` | Structured output parsing for LLM responses. |
| `httpx` | Async HTTP client used for API calls. |
| `mcp` | Model Context Protocol support for tool communication. |
| `lancedb` / `chromadb` | Vector store backends for agent memory. |
| `opentelemetry-sdk` | Observability and tracing for agent runs. |

### Step 4 — Configure your Gemini API Key

1. Get your free API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Open the `.env` file in the project root and paste your key:

```env
GEMINI_API_KEY=AIzaSy...your_real_key_here
```

> **Security note:** The `.env` file is listed in `.gitignore` and will never be committed to version control. Your key is safe.

---

## 🚀 Running the App

### Mode 1 — Browser Web Application (recommended)

Launches a clean, interactive Streamlit dashboard in your browser. Enter your Gemini API Key once in the sidebar — it lives only in your session and is never stored.

```bash
streamlit run app.py
```

Open: [http://localhost:8501](http://localhost:8501)  
To stop: press `Ctrl + C` in the terminal.

#### Live Agent Progress UI

The web app shows a real-time **Agent Pipeline tracker** as the crew executes:

```
⬜  1/6 — 🧬 Taste Profiler             · Breaking down your cinematic DNA...
🔄  2/6 — 🔍 Deep Film Hunter           · Hunting top 3 matching movies from the web...  ← active
⬜  3/6 — 📡 Availability Tracker       · Checking live streaming platforms in India...
⬜  4/6 — 🎬 Pre-Show Curator           · Building your YouTube pre-show playlist...
⬜  5/6 — 🔭 Upcoming Films Scout       · Scanning upcoming releases that match your vibe...
⬜  6/6 — 🎟️  Theatre Now Playing Scout  · Finding movies currently running in theatres...
```

Each row transitions: **⬜ Pending → 🔄 Running (yellow) → ✅ Completed (green)**, driven by CrewAI's `task_callback` hook so the UI updates the moment an agent finishes — no page refresh needed.

### Mode 2 — Terminal CLI

Use this for rapid backend testing, raw agent verbose logs, or headless pipeline runs. Reads the API key from `.env` automatically.

```bash
python3 crew.py
```

To stop early: press `Ctrl + C`.

---

## 🔑 API Key Security Model

| Surface | How the key is handled |
|---|---|
| **Web (`app.py`)** | Entered via a masked password input in the sidebar. Held in browser session memory only — never written to disk or logged. |
| **CLI (`crew.py`)** | Loaded from `.env` via `python-dotenv`. The `.env` file is `.gitignore`'d and stays local. |

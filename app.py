import streamlit as st
import os
import re
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tasks.task_output import TaskOutput

# ── Gemini API key verification ──
def verify_gemini_key(api_key: str) -> tuple[bool, str]:
    try:
        from google import genai as _genai
        client = _genai.Client(api_key=api_key)
        client.models.generate_content(model="gemini-3.5-flash", contents="OK")
        return True, ""
    except Exception as exc:
        msg = str(exc)
        if "API_KEY_INVALID" in msg or "invalid" in msg.lower():
            return False, "Invalid API key — please double-check and try again."
        if "quota" in msg.lower():
            return False, "Quota exceeded for this key. Try a different one."
        return False, f"Could not connect: {msg[:120]}"

# --- Page Configuration ---
st.set_page_config(
    page_title="Cinephile Companion",
    page_icon="🎬",
    layout="centered"
)

# ══════════════════════════════════════════
# GLOBAL STYLES — sticky header + sidebar
# ══════════════════════════════════════════
st.markdown("""
<style>
/* ── Hide only unwanted Streamlit chrome ── */
footer                            { visibility: hidden; }
[data-testid="stDecoration"]      { display: none !important; }
[data-testid="stToolbar"]         { visibility: hidden !important; }

/* ── Restyle the NATIVE Streamlit header (keeps hamburger alive) ── */
header[data-testid="stHeader"] {
    background-color: #0d1117 !important;
    border-bottom: 2px solid #E50914 !important;
    height: 54px !important;
}

/* ── Brand overlay — pointer-events:none so hamburger underneath stays clickable ── */
.cc-brand {
    position: fixed;
    top: 0;
    left: 3.5rem;   /* clear of the hamburger button */
    height: 54px;
    z-index: 9999;
    display: flex;
    align-items: center;
    gap: 14px;
    pointer-events: none;
}
.cc-brand .logo    { font-size: 1.5rem; line-height: 1; }
.cc-brand .brand   {
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.04em;
}
.cc-brand .tagline {
    font-size: 0.72rem;
    color: #6e7681;
    margin-left: 6px;
    font-weight: 400;
}

/* ── Push content below the fixed header ── */
.block-container { padding-top: 74px !important; }
[data-testid="stSidebar"] > div:first-child { padding-top: 64px !important; }

/* ── Sidebar base ── */
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d !important;
}

/* ── Sidebar section labels ── */
.sb-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6e7681;
    padding: 0 0 6px 0;
    margin-top: 4px;
}

/* ── Capability row ── */
.cap-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 7px 0;
    border-bottom: 1px solid #161b22;
}
.cap-row:last-child { border-bottom: none; }
.cap-icon  { font-size: 1rem; line-height: 1.4; min-width: 22px; }
.cap-title { font-size: 0.82rem; font-weight: 600; color: #e6edf3; line-height: 1.3; }
.cap-desc  { font-size: 0.72rem; color: #6e7681; line-height: 1.3; margin-top: 1px; }

/* ── Agent row ── */
.agent-row {
    display: flex;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid #161b22;
}
.agent-row:last-child { border-bottom: none; }
.agent-icon  { font-size: 1rem; line-height: 1.5; min-width: 22px; }
.agent-name  { font-size: 0.82rem; font-weight: 600; color: #e6edf3; }
.agent-model { font-size: 0.68rem; color: #388bfd; font-weight: 500; }
.agent-desc  { font-size: 0.72rem; color: #6e7681; margin-top: 2px; line-height: 1.3; }

/* ── Example prompt pill ── */
.prompt-pill {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.75rem;
    color: #c9d1d9;
    margin-bottom: 6px;
    line-height: 1.4;
    font-style: italic;
}

/* ── API key status badge ── */
.key-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.75rem;
    padding: 4px 10px;
    border-radius: 20px;
    margin-top: 6px;
}
.key-badge.ok  { background: #0d2818; color: #3fb950; border: 1px solid #1a7f37; }
.key-badge.err { background: #1c1207; color: #d29922; border: 1px solid #9e6a03; }

/* ── Security note ── */
.sec-note {
    font-size: 0.68rem;
    color: #484f58;
    margin-top: 8px;
    line-height: 1.4;
}

/* ── Streamlit expander overrides ── */
[data-testid="stExpander"] {
    border: 1px solid #21262d !important;
    border-radius: 6px !important;
    background: #161b22 !important;
}
[data-testid="stExpander"] summary {
    font-size: 0.8rem !important;
    color: #c9d1d9 !important;
    padding: 8px 12px !important;
}

/* ════════════════════════════════
   LANDING PAGE
   ════════════════════════════════ */
.landing-wrap {
    max-width: 640px;
    margin: 40px auto 0;
    text-align: center;
    padding: 0 16px;
}
.landing-logo {
    font-size: 4rem;
    line-height: 1;
    margin-bottom: 14px;
    filter: drop-shadow(0 0 18px rgba(229,9,20,0.5));
}
.landing-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 0.02em;
    margin: 0 0 6px;
}
.landing-badge-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin-bottom: 18px;
}
.badge-inoffice {
    background: #161b22;
    border: 1px solid #E50914;
    color: #E50914;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 20px;
}
.badge-powered {
    font-size: 0.72rem;
    color: #6e7681;
}
.landing-desc {
    font-size: 1rem;
    color: #8b949e;
    line-height: 1.65;
    margin-bottom: 32px;
}
.landing-desc strong { color: #c9d1d9; }

/* Feature grid */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin-bottom: 36px;
}
.feat-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 14px 10px;
    text-align: center;
}
.feat-icon  { font-size: 1.4rem; line-height: 1; margin-bottom: 6px; }
.feat-title { font-size: 0.75rem; font-weight: 600; color: #e6edf3; line-height: 1.3; }
.feat-sub   { font-size: 0.66rem; color: #6e7681; margin-top: 2px; line-height: 1.3; }

/* Key form card */
.key-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 28px 28px 24px;
    text-align: left;
}
.key-card-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #c9d1d9;
    margin-bottom: 4px;
}
.key-card-hint {
    font-size: 0.72rem;
    color: #6e7681;
    margin-bottom: 14px;
    line-height: 1.4;
}
.key-card-hint a { color: #388bfd; text-decoration: none; }

/* Spinner override for landing */
.verify-spinner { text-align: center; color: #6e7681; font-size: 0.8rem; padding: 8px 0; }

/* Error / success banners */
.verify-err {
    background: #1c1207;
    border: 1px solid #9e6a03;
    border-radius: 6px;
    padding: 8px 12px;
    color: #d29922;
    font-size: 0.78rem;
    margin-top: 10px;
}
.verify-ok {
    background: #0d2818;
    border: 1px solid #1a7f37;
    border-radius: 6px;
    padding: 8px 12px;
    color: #3fb950;
    font-size: 0.78rem;
    margin-top: 10px;
}
</style>

<!-- Brand overlay (pointer-events:none — hamburger beneath stays clickable) -->
<div class="cc-brand">
    <span class="logo">🎬</span>
    <span class="brand">Cinephile Companion</span>
    <span class="tagline">Powered by Google Gemini · 4 AI Agents · Real-time Web Search</span>
</div>
""", unsafe_allow_html=True)

# ── Key from session state (set by landing page form) ──
gemini_api_key = st.session_state.get("gemini_api_key", "")

# ══════════════════════════════════════════
# SIDEBAR — Config, Capabilities, Agents
# ══════════════════════════════════════════
with st.sidebar:

    # ── API Key status ──
    st.markdown('<div class="sb-label">🔑 API Configuration</div>', unsafe_allow_html=True)
    if gemini_api_key:
        st.markdown('<div class="key-badge ok">✅ &nbsp; Gemini key active</div>', unsafe_allow_html=True)
        if st.button("🔄 Change Key", use_container_width=True):
            del st.session_state["gemini_api_key"]
            st.rerun()
    else:
        st.markdown('<div class="key-badge err">⚠️ &nbsp; Key required — see main screen</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">🔒 Held in browser session only — never written to disk.</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="border-top:1px solid #21262d"></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Capabilities ──
    st.markdown('<div class="sb-label">🎯 What This Crew Finds</div>', unsafe_allow_html=True)
    capabilities_html = "".join([
        f"""<div class="cap-row">
              <span class="cap-icon">{icon}</span>
              <div>
                <div class="cap-title">{title}</div>
                <div class="cap-desc">{desc}</div>
              </div>
            </div>"""
        for icon, title, desc in [
            ("🎞️", "Top 3 Movie Picks",   "Deep-searched matches for your exact cinematic DNA."),
            ("📡", "Where to Stream",      "Live OTT: Netflix, Prime, Hotstar, Zee5, SonyLIV & more."),
            ("🎬", "Pre-Show Playlist",    "Curated YouTube clips to set the mood before the film."),
            ("🧬", "Cinematic DNA",        "Structural decode: pacing, tropes, tone & thematic beats."),
        ]
    ])
    st.markdown(capabilities_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="border-top:1px solid #21262d"></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Meet the agents ──
    with st.expander("🤖 Meet the 4 AI Agents"):
        agents_html = "".join([
            f"""<div class="agent-row">
                  <span class="agent-icon">{icon}</span>
                  <div>
                    <div class="agent-name">{name}</div>
                    <div class="agent-model">{model}</div>
                    <div class="agent-desc">{desc}</div>
                  </div>
                </div>"""
            for icon, name, model, desc in [
                ("🧬", "Taste Profiler",      "Gemini 3.5 Flash",      "Decodes your prompt into a precise Cinematic DNA. Every other agent builds on this."),
                ("🔍", "Deep Film Hunter",     "Gemini 3.5 Flash",      "Matches DNA to top 3 real-world films via deep web search."),
                ("📡", "Availability Tracker", "Gemini 3.1 Flash-Lite", "Checks live OTT data — subscription, rental, or free."),
                ("🎬", "Pre-Show Curator",     "Gemini 3.1 Flash-Lite", "Builds a YouTube playlist to set the mood before the film."),
            ]
        ])
        st.markdown(agents_html, unsafe_allow_html=True)

    # ── Example prompts ──
    with st.expander("💡 Example Prompts"):
        prompts_html = "".join([
            f'<div class="prompt-pill">{ex}</div>'
            for ex in [
                "A slow-burn psychological thriller with the dread of Parasite but set in rural India.",
                "A fast-paced comedy with the chaotic energy of peak Vadivelu, but in a thriller setting.",
                "Something with the visual beauty of Wong Kar-wai but the emotional rawness of Taare Zameen Par.",
                "A grounded sci-fi — no space opera, just near-future tech anxiety like Ex Machina.",
                "A Telugu masala action film with Pushpa energy but a stronger female lead.",
                "A feel-good road trip mixing the warmth of 3 Idiots with the irreverence of Dumb and Dumber.",
            ]
        ])
        st.markdown(prompts_html, unsafe_allow_html=True)

# ══════════════════════════════════════════
# LANDING PAGE — shown when no key is set
# ══════════════════════════════════════════
if not gemini_api_key:

    features = [
        ("🎞️", "Top 3 Picks",      "Deep-matched to your cinematic DNA"),
        ("📡", "Live Streaming",    "Netflix · Prime · Hotstar & more"),
        ("🎬", "Pre-Show Playlist", "YouTube clips to set the mood"),
        ("🧬", "Cinematic DNA",     "Pacing · tone · tropes decoded"),
    ]
    feat_cards = "".join(
        f'<div class="feat-card"><div class="feat-icon">{icon}</div>'
        f'<div class="feat-title">{title}</div>'
        f'<div class="feat-sub">{sub}</div></div>'
        for icon, title, sub in features
    )

    st.markdown(f"""
    <div class="landing-wrap">
        <div class="landing-logo">🎬</div>
        <h1 class="landing-title">Cinephile Companion</h1>
        <div class="landing-badge-row">
            <span class="badge-inoffice">InOffice</span>
            <span class="badge-powered">Powered by Google Gemini · 4 AI Agents · Real-time Web Search</span>
        </div>
        <p class="landing-desc">
            Tell us your <strong>movie vibe</strong> — abstract, niche, or hyper-specific — and a crew of
            <strong>4 specialised AI agents</strong> will research your complete movie night in real-time:
            from top matches and streaming links to a curated pre-show playlist.
        </p>
        <div class="feature-grid">{feat_cards}</div>
    </div>
    """, unsafe_allow_html=True)

    # Key setup form
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown('<div class="key-card">', unsafe_allow_html=True)
        st.markdown('<div class="key-card-title">🔑 Connect your Gemini API Key</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="key-card-hint">Get a free key from '
            '<a href="https://aistudio.google.com/app/apikey" target="_blank">Google AI Studio</a>. '
            'Held in browser session only — never stored or logged.</div>',
            unsafe_allow_html=True,
        )

        with st.form("landing_key_form", clear_on_submit=False):
            raw_key = st.text_input(
                "API Key",
                type="password",
                placeholder="AIzaSy…",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button(
                "Connect to Gemini →",
                use_container_width=True,
                type="primary",
            )

        if submitted:
            if not raw_key.strip():
                st.markdown('<div class="verify-err">⚠️ Please paste your API key before connecting.</div>',
                            unsafe_allow_html=True)
            else:
                with st.spinner("Verifying key…"):
                    ok, err_msg = verify_gemini_key(raw_key.strip())
                if ok:
                    st.session_state["gemini_api_key"] = raw_key.strip()
                    st.markdown('<div class="verify-ok">✅ Key verified — loading your workspace…</div>',
                                unsafe_allow_html=True)
                    st.rerun()
                else:
                    st.markdown(f'<div class="verify-err">❌ {err_msg}</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

# Initialise chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Welcome message — shown only before first conversation
if not st.session_state.chat_history:
    with st.chat_message("assistant", avatar="🎬"):
        st.markdown(
            """
            Hey there, Cinephile! 👋

            Tell me your **movie vibe** — as abstract, niche, or specific as you like — and my crew of **4 AI agents** will research and package your complete movie night:

            `🎞️ Top 3 matches` &nbsp;·&nbsp; `📡 Where to stream` &nbsp;·&nbsp; `🎬 Pre-show playlist`

            ---
            *Tip: the more specific your vibe, the better the picks. Try something like:*
            *"A slow-burn thriller with rural dread, like Parasite but set in India"*

            Or browse the **Example Prompts** in the sidebar for inspiration.
            """
        )

# Render existing conversation history
for msg in st.session_state.chat_history:
    avatar = "🎬" if msg["role"] == "assistant" else "🧑"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── Chat input (pinned to bottom by Streamlit) ──
user_vibe = st.chat_input("Describe your movie vibe…")

if user_vibe:
    # Extract requested movie count from the prompt (default 3, clamp 1-10)
    _num_match = re.search(
        r'\b(\d+)\s*(?:movies?|films?|picks?|recommendations?|titles?|results?)'
        r'|(?:top|best|give\s+me|show\s+me|find)\s+(\d+)\b',
        user_vibe, re.IGNORECASE
    )
    if _num_match:
        movie_count = max(1, min(int(_num_match.group(1) or _num_match.group(2)), 10))
    else:
        movie_count = 3

    # Show the user message immediately
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_vibe)
    st.session_state.chat_history.append({"role": "user", "content": user_vibe})

    # Assistant response — pipeline + result live inside one bubble
    with st.chat_message("assistant", avatar="🎬"):

        # ── Pipeline tracker ──
        PIPELINE = [
            ("🧬", "Taste Profiler",      "Breaking down your cinematic DNA..."),
            ("🔍", "Deep Film Hunter",     f"Hunting top {movie_count} matching movies from the web..."),
            ("📡", "Availability Tracker", "Checking live streaming platforms in India..."),
            ("🎬", "Pre-Show Curator",     "Building your YouTube pre-show playlist..."),
        ]
        TOTAL = len(PIPELINE)

        st.markdown("**🔄 Agent Pipeline**")
        progress_bar = st.progress(0, text="Starting crew...")
        step_slots   = [st.empty() for _ in PIPELINE]
        spinner_slot = st.empty()
        task_counter = [0]
        agent_outputs = []   # list of (icon, agent_name, raw_output)

        def _render_row(idx: int, state: str) -> None:
            icon, name, desc = PIPELINE[idx]
            label = f"{idx + 1}/{TOTAL}"
            if state == "pending":
                step_slots[idx].markdown(
                    f"⬜ &nbsp; **{label} — {icon} {name}** &nbsp;·&nbsp; "
                    f"<span style='color:grey'>{desc}</span>",
                    unsafe_allow_html=True
                )
            elif state == "running":
                step_slots[idx].markdown(
                    f"🔄 &nbsp; **{label} — {icon} {name}** &nbsp;·&nbsp; "
                    f"<span style='color:#F4C430'><em>{desc}</em></span>",
                    unsafe_allow_html=True
                )
            else:
                step_slots[idx].markdown(
                    f"✅ &nbsp; **{label} — {icon} {name}** &nbsp;·&nbsp; "
                    f"<span style='color:#3CB371'>Completed</span>",
                    unsafe_allow_html=True
                )

        def _show_spinner(agent_name: str) -> None:
            spinner_slot.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;"
                f"padding:10px 4px;border-top:1px solid #21262d;margin-top:4px;'>"
                f"<span style='font-size:1.1rem;display:inline-block;"
                f"animation:spin 1s linear infinite;'>⚙️</span>"
                f"<span style='color:#F4C430;font-size:0.8rem;'>"
                f"<em>{agent_name} is working…</em></span>"
                f"</div>"
                f"<style>@keyframes spin{{from{{transform:rotate(0deg)}}"
                f"to{{transform:rotate(360deg)}}}}</style>",
                unsafe_allow_html=True
            )

        for i in range(TOTAL):
            _render_row(i, "pending")
        _render_row(0, "running")
        _show_spinner(PIPELINE[0][1])
        progress_bar.progress(0, text=f"Agent 1/{TOTAL} — {PIPELINE[0][1]} is working...")

        def on_task_complete(task_output: TaskOutput) -> None:
            idx = task_counter[0]
            icon, name, _ = PIPELINE[idx]
            agent_outputs.append((icon, name, task_output.raw))
            _render_row(idx, "done")
            task_counter[0] += 1
            nxt = task_counter[0]
            pct = int((nxt / TOTAL) * 100)
            if nxt < TOTAL:
                _render_row(nxt, "running")
                _show_spinner(PIPELINE[nxt][1])
                progress_bar.progress(
                    pct,
                    text=f"Agent {nxt + 1}/{TOTAL} — {PIPELINE[nxt][1]} is working..."
                )
            else:
                spinner_slot.empty()
                progress_bar.progress(100, text="All agents done ✅")

        # ── Slot to render per-agent output expanders once collected ──
        agent_outputs_slot = st.container()

        st.divider()

        # ── LLMs ──
        agentic_brain_llm = LLM(
            model="gemini/gemini-3.5-flash",
            api_key=gemini_api_key,
            config={"tools": [{"google_search": {}}]}
        )
        utility_worker_llm = LLM(
            model="gemini/gemini-3.1-flash-lite",
            api_key=gemini_api_key,
            config={"tools": [{"google_search": {}}]}
        )

        # ── Agents ──
        taste_profiler = Agent(
            role="Cinematic Taste Profiler & Film Critic",
            goal="Translate abstract human vibes, moods, and specific regional tropes into concrete narrative markers.",
            backstory="You are an elite film critic who breaks down abstract vibes into structural movie markers.",
            verbose=True, llm=agentic_brain_llm
        )
        deep_searcher = Agent(
            role="Deep Film Hunter",
            goal="Scan reviews, film databases, and discussions to find the top 3 absolute best movie matches.",
            backstory="You are an investigative researcher who matches complex cinematic DNA profiles to real-world movies.",
            verbose=True, llm=agentic_brain_llm
        )
        availability_tracker = Agent(
            role="Streaming Availability Broker",
            goal="Find exactly where the selected movies are streaming regionally in real-time.",
            backstory="You find exactly which major platforms hold the streaming rights for any given movie in India.",
            verbose=True, llm=utility_worker_llm
        )
        pre_show_curator = Agent(
            role="YouTube Pre-Show Playlist DJ",
            goal="Compile a short, highly engaging YouTube playlist tailored to the selected movies.",
            backstory="You find high-energy trailers, clips, or legendary regional comedy clips for the pre-show wait.",
            verbose=True, llm=utility_worker_llm
        )

        # ── Tasks ──
        task_profile_taste = Task(
            description=f"Analyze the user's highly specific request: '{user_vibe}'. Break this down into a definitive list of narrative markers.",
            expected_output="A comprehensive breakdown of the cinematic DNA requested.",
            agent=taste_profiler, callback=on_task_complete
        )
        task_search_films = Task(
            description=f"Using the cinematic DNA profile, search the web to find the top {movie_count} movies that embody: '{user_vibe}'.",
            expected_output=(
                f"For each of the {movie_count} recommended movies, provide: Title, Year, Language, Country, "
                "Director, Main Cast (up to 3 names), Genre tags, Runtime, IMDb/Letterboxd rating, "
                "a 2-3 sentence plot synopsis, and a concise explanation of why it matches the user's vibe."
            ),
            agent=deep_searcher, callback=on_task_complete
        )
        task_track_availability = Task(
            description=f"Take the top {movie_count} movies identified by the Deep Searcher and find their current streaming availability in India (Netflix, Prime Video, Hotstar, Zee5, etc).",
            expected_output=(
                f"For each of the {movie_count} movies: the streaming platform(s) available in India, "
                "the access type (subscription / rental / free), and a direct platform URL if available."
            ),
            agent=availability_tracker, callback=on_task_complete
        )
        task_curate_preshow = Task(
            description=f"Based on the final {movie_count} movie selections, search for 3-4 high-quality YouTube videos (trailers, interviews, classic comedy sets) to create a pre-show playlist.",
            expected_output=(
                "A complete, richly formatted markdown report structured as follows:\n\n"
                "## 🎬 Your Movie Night Picks\n\n"
                f"For each of the {movie_count} movies, render a section like:\n\n"
                "### 🎥 [Movie Title] (Year)\n"
                "| Field | Details |\n"
                "|---|---|\n"
                "| **Language / Country** | ... |\n"
                "| **Director** | ... |\n"
                "| **Cast** | ... |\n"
                "| **Genre** | ... |\n"
                "| **Runtime** | ... |\n"
                "| **Rating** | ... |\n\n"
                "**Synopsis:** 2-3 sentence plot summary.\n\n"
                "**Why it matches your vibe:** one concise paragraph.\n\n"
                "**📡 Where to Watch (India):** Platform name · Access type (e.g. Netflix · Subscription)\n\n"
                "---\n\n"
                "After all movie sections, add:\n\n"
                "## 🍿 Pre-Show Playlist\n"
                "A numbered list of 3-4 YouTube entries, each with: title, video URL, and one line on why it sets the mood."
            ),
            agent=pre_show_curator, callback=on_task_complete
        )
        # ── Assemble & run ──
        web_crew = Crew(
            agents=[taste_profiler, deep_searcher, availability_tracker, pre_show_curator],
            tasks=[task_profile_taste, task_search_films, task_track_availability, task_curate_preshow],
            process=Process.sequential,
            verbose=True
        )

        final_report = web_crew.kickoff()
        report_text  = str(final_report)

        # ── Per-agent collapsible outputs ──
        with agent_outputs_slot:
            if agent_outputs:
                st.markdown("**🤖 Agent Insights** — *expand to see each agent's analysis*")
                for icon, name, raw in agent_outputs:
                    with st.expander(f"{icon} {name} — Final Answer", expanded=False):
                        st.markdown(raw)

        st.markdown(report_text)

    # Persist only the clean report in history (not the pipeline tracker)
    st.session_state.chat_history.append({"role": "assistant", "content": report_text})

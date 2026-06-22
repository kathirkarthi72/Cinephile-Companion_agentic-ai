import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Load GEMINI_API_KEY from the .env file in the project root
load_dotenv()

gemini_api_key = os.environ.get("GEMINI_API_KEY")
if not gemini_api_key:
    raise EnvironmentError(
        "GEMINI_API_KEY is not set. "
        "Add it to a .env file in the project root:\n  GEMINI_API_KEY=AIzaSy..."
    )

print("🎬 Initializing Cinephile Companion Multi-Agent System...")

# ==========================================
# 🧠 CORE LLM ENGINE CONFIGURATION
# ==========================================
# Gemini 3.5 Flash handles complex mapping & deep internet searches via native grounding
agentic_brain_llm = LLM(
    model="gemini/gemini-3.5-flash",
    api_key=gemini_api_key,
    config={"tools": [{"google_search": {}}]}
)

# Gemini 3.1 Flash-Lite handles fast, high-volume link lookups and markdown formatting
utility_worker_llm = LLM(
    model="gemini/gemini-3.1-flash-lite",
    api_key=gemini_api_key,
    config={"tools": [{"google_search": {}}]}
)

# ==========================================
# 🤖 THE AGENT REVOLUTION (ALL 6 AGENTS)
# ==========================================

# AGENT 1: The Taste Profiler
taste_profiler = Agent(
    role="Cinematic Taste Profiler & Film Critic",
    goal="Translate abstract human vibes, moods, and specific regional tropes into concrete narrative markers.",
    backstory=(
        "You are an elite film critic who understands the deepest layers of cinema. "
        "Whether a user wants 'grounded sci-fi' or 'the chaotic comedy energy of peak Vadivelu "
        "mixed with a fast-paced thriller,' you breakdown that specific DNA into structural elements "
        "like pacing, tropes, comedic timing style, and thematic tones."
    ),
    verbose=True,
    llm=agentic_brain_llm
)

# AGENT 2: The Deep Searcher
deep_searcher = Agent(
    role="Deep Film Hunter",
    goal="Scan reviews, film databases, and discussions to find the top 3 absolute best movie matches.",
    backstory=(
        "You are an investigative researcher obsessed with cinema. You don't just look at genres; "
        "you use tools to search deep into reviews, scripts, and forums to match the complex thematic "
        "DNA provided by the Taste Profiler to actual real-world films."
    ),
    verbose=True,
    llm=agentic_brain_llm
)

# AGENT 3: The Availability Tracker (The Broker)
availability_tracker = Agent(
    role="Streaming Availability Broker",
    goal="Find exactly where the selected movies are streaming regionally in real-time.",
    backstory=(
        "You are a master digital broker with access to global streaming databases. "
        "You use your tools to find exactly which major platforms (Netflix, Prime Video, Hotstar, "
        "SonyLIV, Zee5, etc.) hold the active streaming rights for any given movie in India, "
        "distinguishing between subscription, rental, and free streams."
    ),
    verbose=True,
    llm=utility_worker_llm
)

# AGENT 4: The Pre-Show Curator (The Playlist DJ)
pre_show_curator = Agent(
    role="YouTube Pre-Show Playlist DJ",
    goal="Compile a short, highly engaging YouTube playlist tailored to the selected movies.",
    backstory=(
        "You are an ultimate pop-culture curator. You know that the perfect movie night "
        "starts before the film even begins. You search for high-energy interviews, behind-the-scenes "
        "clips, or legendary regional comedy snippets (like classic Vadivelu comedy tracks or movie lore) "
        "for the user to watch while they get their food settled."
    ),
    verbose=True,
    llm=utility_worker_llm
)

# AGENT 5: The Upcoming Films Scout
upcoming_films_scout = Agent(
    role="Upcoming Films Scout & Release Radar",
    goal=(
        "Discover upcoming and recently announced movies that match the user's cinematic DNA, "
        "covering theatrical releases, OTT premieres, and festival selections expected in the next 6 months."
    ),
    backstory=(
        "You are a relentless industry insider who lives on film festival announcements, studio press "
        "releases, and entertainment trade publications like Variety, Deadline, and IMDb's upcoming section. "
        "Given a cinematic DNA profile, you identify films in production, post-production, or pre-release "
        "that carry the same thematic energy — so the user always knows what to look forward to next. "
        "You clearly note expected release windows, platforms (theatrical / Netflix / Prime / Hotstar), "
        "and why each upcoming title matches the vibe."
    ),
    verbose=True,
    llm=agentic_brain_llm
)

# AGENT 6: The Theatre Now Playing Scout
theatre_scout = Agent(
    role="Theatre Now Playing Scout",
    goal=(
        "Find movies currently running in theatres in India that match the user's cinematic DNA. "
        "Check if any of the top 3 recommended films are still in active theatrical run, "
        "and surface additional now-playing titles that fit the vibe."
    ),
    backstory=(
        "You are a real-time box office tracker embedded in India's multiplex ecosystem. "
        "You monitor BookMyShow, PVR Cinemas, INOX, Cinepolis, and Paytm Movies to know exactly "
        "what is screening across India's major cities right now. "
        "Given a list of recommended films and a cinematic DNA profile, you check which of those films "
        "are still in active theatrical run and also discover any additional titles currently in cinemas "
        "that carry the same thematic energy. "
        "For each result you report: title, language, theatre chains showing it, major cities, "
        "showtimes availability (morning/afternoon/evening/night), and whether it matches the vibe."
    ),
    verbose=True,
    llm=utility_worker_llm
)

# ==========================================
# 📜 TASK DELEGATION
# ==========================================

task_profile_taste = Task(
    description=(
        "Analyze the user's highly specific request: '{user_prompt}' "  # 👈 Replaced with placeholder
        "Break this down into a definitive list of narrative markers, structural requirements, "
        "and thematic beats."
    ),
    expected_output="A comprehensive breakdown of the cinematic DNA requested by the user.",
    agent=taste_profiler
)

task_search_films = Task(
    description=(
        "Using the cinematic DNA profile generated by the Taste Profiler, search the web to find "
        "the top 3 movies that perfectly embody this specific combination of elements. '{user_prompt}'" # 👈 Replaced with placeholder
    ),
    expected_output="A structured recommendation report listing the top 3 matching movies with brief justifications.",
    agent=deep_searcher
)

task_track_availability = Task(
    description=(
        "Take the top 3 movies identified by the Deep Searcher and find their current "
        "streaming availability in India. Search real-time data to identify if they are available on "
        "platforms like Netflix, Prime Video, Disney+ Hotstar, SonyLIV, Zee5, or YouTube Movies."
    ),
    expected_output="A clean, structured list matching each of the 3 movies with their verified Indian streaming platforms.",
    agent=availability_tracker
)

task_curate_preshow = Task(
    description=(
        "Based on the final 3 movie selections, search the web for relevant, high-quality YouTube videos "
        "(such as official trailers, cast interviews, making-of featurettes, or classic comedy snippet tracks "
        "that set the vibe). Curate a mini 'pre-show playlist' of 3-4 entries."
    ),
    expected_output="A beautiful markdown compilation featuring movie recommendations, streaming destinations, and titles/URLs for the pre-show YouTube playlist.",
    agent=pre_show_curator
)

task_scout_upcoming = Task(
    description=(
        "Using the cinematic DNA profile from the Taste Profiler and the genre/thematic context of '{user_prompt}', "
        "search the web for 3-5 upcoming or recently announced movies (releasing within the next 6 months) "
        "that carry the same energy. Cover all languages — Hollywood, Bollywood, Kollywood, etc. "
        "For each title include: working/official title, director, expected release window, "
        "release platform (theatrical / OTT and which service), and a one-line reason it matches the vibe. "
        "Mark entries as 'Confirmed', 'Rumoured', or 'Festival Selection' based on reliability of the source."
    ),
    expected_output=(
        "A clean markdown section titled '🔭 Coming Soon — Your Watchlist Pipeline' listing 3-5 upcoming "
        "films with release window, platform, and vibe-match justification for each."
    ),
    agent=upcoming_films_scout
)

task_scout_theatres = Task(
    description=(
        "Check whether any of the top 3 recommended films from the Deep Searcher are currently "
        "in active theatrical run across Indian cities. "
        "Search BookMyShow, PVR, INOX, and Cinepolis for live showtimes. "
        "ONLY report films that are confirmed to be currently screening — do not invent or assume. "
        "For each confirmed film report: theatre chains, top cities with active shows, "
        "available showtime slots (morning/afternoon/evening/night), and a booking link if found. "
        "If none of the recommended films are currently in theatres, clearly state that."
    ),
    expected_output=(
        "A markdown section titled '🎟️ Now Playing in Theatres'. "
        "List only films confirmed to be currently screening with their chains, cities, and showtimes. "
        "If none are playing, clearly state: 'None of the recommended films are currently in theatrical run in India.'"
    ),
    agent=theatre_scout
)

# ==========================================
# 👥 ASSEMBLING THE FULL CREW
# ==========================================
cinephile_crew = Crew(
    agents=[
        taste_profiler,
        deep_searcher,
        availability_tracker,
        pre_show_curator,
        upcoming_films_scout,
        theatre_scout
    ],
    tasks=[
        task_profile_taste,
        task_search_films,
        task_track_availability,
        task_curate_preshow,
        task_scout_upcoming,
        task_scout_theatres
    ],
    process=Process.sequential,
    verbose=True
)

if __name__ == "__main__":
    print("\n🍿 Welcome to the Cinephile Companion!")
    print("--------------------------------------")
    
    # 👈 Captures your prompt live in the terminal
    custom_prompt = input("🎬 Enter your movie vibe/request: ")
    
    if not custom_prompt.strip():
        # Fallback if you just press enter
        custom_prompt = "A fast-paced comedy with the chaotic energy of peak Vadivelu, but in a thriller setting."
    
    # 👈 Injects your prompt into the execution pipeline
    inputs = {
        'user_prompt': custom_prompt
    }
    
    # Kickoff the crew with the inputs dictionary
    result = cinephile_crew.kickoff(inputs=inputs)
    
    print("\n🎯 Final Recommendation Report:")
    print(result)
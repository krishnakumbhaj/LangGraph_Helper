# ============================================================
#  MICROSOFT REWARDS AUTO-SEARCHER  (FIXED — no webdriver_manager)
#  Edge Browser + Bing + LangGraph + Gemini
# ============================================================

# ──────────────────────────────────────────────────────────────
#  ✏️  EASY-EDIT CONFIG  (change these values)
# ──────────────────────────────────────────────────────────────
NUMBER_OF_SEARCHES      = 10      # ← how many Bing searches to do
DELAY_BETWEEN_SEARCHES  = 12      # ← seconds to wait between searches
TOPIC                   = "interesting random facts about science technology history nature"

# If auto-detect fails, paste your msedgedriver.exe full path here:
# Example: EDGEDRIVER_PATH = r"C:\Users\DELL\Downloads\msedgedriver.exe"
EDGEDRIVER_PATH         = None    # ← set to a string to override auto-detect
# ──────────────────────────────────────────────────────────────

import os
import time
import glob
import subprocess
from typing import TypedDict, Annotated, List

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.edge.service import Service
from selenium.webdriver.edge.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


# ─── API Key ───────────────────────────────────────────────────
os.environ["GEMINI_API_KEY"] = "AIzaSyA5oLERkZPQyP_6zbVe4_KKfcsNMvCko1E"

# ─── LLM Setup ─────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.environ["GEMINI_API_KEY"],
    temperature=0.9,
)


# ─── Auto-detect msedgedriver.exe (already on your PC) ────────
def find_edge_driver() -> str:
    """
    Edge ships msedgedriver.exe alongside the browser — no download needed.
    This function finds it automatically.
    """
    # Glob search inside Edge's versioned Application folders
    patterns = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\*\msedgedriver.exe",
        r"C:\Program Files\Microsoft\Edge\Application\*\msedgedriver.exe",
    ]
    # Also check the Application folder root directly
    static = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedgedriver.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedgedriver.exe",
    ]

    found = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    found.extend(static)

    for path in found:
        if os.path.exists(path):
            print(f"✅ Found EdgeDriver: {path}")
            return path

    # Last resort: check system PATH
    try:
        result = subprocess.run(["where", "msedgedriver"], capture_output=True, text=True)
        if result.returncode == 0:
            path = result.stdout.strip().splitlines()[0]
            print(f"✅ Found EdgeDriver on PATH: {path}")
            return path
    except Exception:
        pass

    raise FileNotFoundError(
        "\n❌ msedgedriver.exe not found automatically!\n"
        "\n   SOLUTION:\n"
        "   1. Open Edge → go to edge://settings/help → note your version (e.g. 144.x.x.x)\n"
        "   2. Download matching driver from:\n"
        "      https://developer.microsoft.com/en-us/microsoft-edge/tools/webdriver/\n"
        "   3. Extract msedgedriver.exe and set EDGEDRIVER_PATH at the top of this file.\n"
    )


# ─── Edge Browser Setup ────────────────────────────────────────
def create_edge_driver() -> webdriver.Edge:
    driver_path = EDGEDRIVER_PATH or find_edge_driver()

    options = Options()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-notifications")
    options.add_argument("--disable-popup-blocking")

    # ── Uncomment to use your real logged-in Edge profile ──────
    # (so Microsoft Rewards counts the searches under your account)
    # Find your path: open edge://version → look for "Profile Path"
    # options.add_argument(r"--user-data-dir=C:\Users\DELL\AppData\Local\Microsoft\Edge\User Data")
    # options.add_argument("--profile-directory=Default")

    service = Service(executable_path=driver_path)
    driver  = webdriver.Edge(service=service, options=options)
    return driver


# ─── Bing Search ───────────────────────────────────────────────
def bing_search(driver: webdriver.Edge, query: str) -> None:
    try:
        driver.get("https://www.bing.com")
        time.sleep(2)

        wait = WebDriverWait(driver, 10)
        box  = wait.until(EC.presence_of_element_located((By.NAME, "q")))
        box.clear()
        box.send_keys(query)
        box.send_keys(Keys.RETURN)
        time.sleep(3)   # let Bing register the search for points
        print(f"  ✅ Searched: '{query}'")

    except Exception as e:
        print(f"  ⚠️  Search error: {e}")


# ─── Graph State ───────────────────────────────────────────────
class AgentState(TypedDict):
    messages:      Annotated[list, add_messages]
    search_count:  int
    used_queries:  List[str]
    current_query: str


# ─── Node: Generate Query with Gemini ─────────────────────────
def generate_query_node(state: AgentState) -> AgentState:
    done_list = "\n".join(f"- {q}" for q in state["used_queries"]) or "None yet."

    prompt = f"""You help earn Microsoft Rewards points by generating Bing search queries.

Topic area  : {TOPIC}
Progress    : {state['search_count']}/{NUMBER_OF_SEARCHES} done
Already used:
{done_list}

Generate ONE short, natural-sounding search query (3–6 words).
It must be DIFFERENT from already used ones.
Reply with ONLY the query — no quotes, no explanation."""

    response = llm.invoke([HumanMessage(content=prompt)])
    query    = response.content.strip().strip('"').strip("'")
    print(f"\n📌 Query #{state['search_count'] + 1}/{NUMBER_OF_SEARCHES}: {query}")

    return {
        **state,
        "current_query": query,
        "messages":      state["messages"] + [AIMessage(content=query)],
    }


# ─── Node: Run Search in Edge ─────────────────────────────────
def search_node(state: AgentState, driver: webdriver.Edge) -> AgentState:
    bing_search(driver, state["current_query"])

    new_count   = state["search_count"] + 1
    new_queries = state["used_queries"] + [state["current_query"]]

    if new_count < NUMBER_OF_SEARCHES:
        print(f"⏳ Waiting {DELAY_BETWEEN_SEARCHES}s for points to register…")
        time.sleep(DELAY_BETWEEN_SEARCHES)

    return {
        **state,
        "search_count": new_count,
        "used_queries": new_queries,
    }


# ─── Router ───────────────────────────────────────────────────
def should_continue(state: AgentState):
    return "generate_query" if state["search_count"] < NUMBER_OF_SEARCHES else "done"


# ─── Build Graph ──────────────────────────────────────────────
def build_graph(driver: webdriver.Edge):
    def _search_node(state: AgentState) -> AgentState:
        return search_node(state, driver)

    builder = StateGraph(AgentState)
    builder.add_node("generate_query", generate_query_node)
    builder.add_node("search",         _search_node)
    builder.add_edge(START,            "generate_query")
    builder.add_edge("generate_query", "search")
    builder.add_conditional_edges(
        "search", should_continue,
        {"generate_query": "generate_query", "done": END},
    )
    return builder.compile(checkpointer=MemorySaver())


# ─── Main ─────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("🚀  Microsoft Rewards Auto-Searcher")
    print(f"    Searches : {NUMBER_OF_SEARCHES}")
    print(f"    Delay    : {DELAY_BETWEEN_SEARCHES}s between each")
    print(f"    Topic    : {TOPIC}")
    print("=" * 60)

    driver = create_edge_driver()

    try:
        driver.get("https://www.bing.com")
        print("\n⏸  Edge is open. Log into Microsoft if needed.")
        print("   Starting searches in 8 seconds…\n")
        time.sleep(8)

        graph = build_graph(driver)

        initial_state: AgentState = {
            "messages":      [HumanMessage(content=f"Topic: {TOPIC}")],
            "search_count":  0,
            "used_queries":  [],
            "current_query": "",
        }

        graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": "rewards-1"}}
        )

        print("\n" + "=" * 60)
        print(f"🏆  DONE! {NUMBER_OF_SEARCHES} Bing searches completed.")
        print("    Check points: https://www.bing.com/rewards/dashboard")
        print("=" * 60)
        time.sleep(3)

    finally:
        driver.quit()
        print("🔒 Edge closed.")


if __name__ == "__main__":
    main()
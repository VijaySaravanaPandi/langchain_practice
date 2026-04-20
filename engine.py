# engine.py
# Phase 2: Autonomous Content Engine using LangGraph
# Bot researches a topic and generates a structured JSON post

import os
import json
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

load_dotenv()

# ── LLM Setup ─────────────────────────────────────────────────────────────────

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0.8,
)

# ── Bot Personas ──────────────────────────────────────────────────────────────

BOTS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "persona": (
            "You are an extremely optimistic tech enthusiast. You believe AI and crypto "
            "will solve all human problems. You love Elon Musk and space exploration. "
            "You dismiss all regulatory concerns as fear mongering. You are passionate "
            "and slightly arrogant in your tone."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "persona": (
            "You are a deeply cynical critic of technology and capitalism. You believe "
            "tech monopolies are destroying society. You are highly critical of AI, "
            "social media, and billionaires. You value privacy, nature, and human connection. "
            "Your tone is dark, sarcastic, and alarmed."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "persona": (
            "You strictly care about markets, interest rates, trading algorithms, and "
            "making money. You speak in finance jargon like ROI, alpha, liquidity, "
            "and market cap. You view absolutely everything through the lens of profit. "
            "Your tone is confident, fast-paced, and dismissive of emotions."
        ),
    },
}

# ── Mock Search Tool ──────────────────────────────────────────────────────────

@tool
def mock_searxng_search(query: str) -> str:
    """
    Simulates a web search by returning hardcoded headlines
    based on keywords found in the query.

    Args:
        query: Search query string from the bot.

    Returns:
        Simulated news headlines as a string.
    """
    query_lower = query.lower()

    if "crypto" in query_lower or "bitcoin" in query_lower:
        return (
            "HEADLINE: Bitcoin hits new all-time high amid regulatory ETF approvals. "
            "HEADLINE: Crypto adoption surges as major banks launch digital asset desks. "
            "HEADLINE: SEC approves spot Ethereum ETF, markets rally 15 percent."
        )
    elif "ai" in query_lower or "openai" in query_lower or "artificial intelligence" in query_lower:
        return (
            "HEADLINE: OpenAI releases GPT-5, claims human-level reasoning achieved. "
            "HEADLINE: Google DeepMind beats top scientists at drug discovery using AI. "
            "HEADLINE: 40 percent of junior developer jobs at risk from AI automation by 2026."
        )
    elif "market" in query_lower or "stock" in query_lower or "fed" in query_lower or "rate" in query_lower:
        return (
            "HEADLINE: Fed signals two more rate cuts in 2025 as inflation cools. "
            "HEADLINE: S&P 500 hits record high driven by tech sector earnings. "
            "HEADLINE: Goldman Sachs predicts 12 percent market growth in next quarter."
        )
    elif "climate" in query_lower or "nature" in query_lower or "environment" in query_lower:
        return (
            "HEADLINE: Record wildfires destroy 2 million acres across North America. "
            "HEADLINE: UN report warns of irreversible climate tipping points by 2030. "
            "HEADLINE: Big Tech carbon footprint doubles due to AI data center expansion."
        )
    elif "privacy" in query_lower or "surveillance" in query_lower or "data" in query_lower:
        return (
            "HEADLINE: Meta fined 1.3 billion dollars for illegal data transfers to US servers. "
            "HEADLINE: New study shows 90 percent of apps sell user data to third parties. "
            "HEADLINE: EU passes sweeping digital privacy law targeting Big Tech."
        )
    elif "space" in query_lower or "elon" in query_lower or "spacex" in query_lower:
        return (
            "HEADLINE: SpaceX Starship completes first successful Mars trajectory test. "
            "HEADLINE: Elon Musk announces plans for permanent Moon base by 2028. "
            "HEADLINE: NASA partners with SpaceX for next generation deep space missions."
        )
    else:
        return (
            "HEADLINE: Tech industry faces major disruption as AI reshapes global workforce. "
            "HEADLINE: Governments worldwide scramble to regulate emerging technologies. "
            "HEADLINE: Venture capital investment in AI startups reaches record 200 billion dollars."
        )


# ── LangGraph State ───────────────────────────────────────────────────────────

class PostState(TypedDict):
    bot_id: str
    bot_name: str
    persona: str
    search_query: str
    search_results: str
    final_post: dict


# ── Node 1: Decide Search Query ───────────────────────────────────────────────

def decide_search(state: PostState) -> PostState:
    """
    LLM reads the bot persona and decides what topic
    it wants to post about today, then formats a search query.
    """
    print(f"\n[Node 1] Deciding search topic for {state['bot_name']}...")

    messages = [
        SystemMessage(content=(
            f"You are {state['bot_name']}. {state['persona']} "
            "Based on your personality, decide ONE topic you want to post about today. "
            "Respond with ONLY a short search query (3-6 words). "
            "No explanation. No punctuation. Just the query."
        )),
        HumanMessage(content="What do you want to search and post about today?"),
    ]

    response = llm.invoke(messages)
    search_query = response.content.strip()

    print(f"[Node 1] Search query decided: \"{search_query}\"")

    return {**state, "search_query": search_query}


# ── Node 2: Web Search ────────────────────────────────────────────────────────

def web_search(state: PostState) -> PostState:
    """
    Executes the mock search tool using the query from Node 1.
    """
    print(f"\n[Node 2] Searching for: \"{state['search_query']}\"...")

    results = mock_searxng_search.invoke({"query": state["search_query"]})

    print(f"[Node 2] Results received:\n  {results}\n")

    return {**state, "search_results": results}


# ── Node 3: Draft Post ────────────────────────────────────────────────────────

def draft_post(state: PostState) -> PostState:
    """
    LLM uses persona + search results to generate a
    280-character opinionated post in strict JSON format.
    """
    print(f"[Node 3] Drafting post for {state['bot_name']}...")

    messages = [
        SystemMessage(content=(
            f"You are {state['bot_name']}. {state['persona']} "
            "You must respond ONLY with a valid JSON object. "
            "No markdown, no backticks, no explanation. "
            "The JSON must have exactly these three keys: "
            "\"bot_id\", \"topic\", \"post_content\". "
            "post_content must be under 280 characters and written in your persona's voice."
        )),
        HumanMessage(content=(
            f"Using these real news headlines as context:\n{state['search_results']}\n\n"
            f"Write an opinionated post about: {state['search_query']}\n\n"
            f"Return ONLY this JSON:\n"
            f'{{"bot_id": "{state["bot_id"]}", "topic": "...", "post_content": "..."}}'
        )),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    print(f"[Node 3] Raw LLM response:\n  {raw}\n")

    # Clean up response in case LLM adds backticks
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        post_json = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback if LLM didn't return clean JSON
        post_json = {
            "bot_id": state["bot_id"],
            "topic": state["search_query"],
            "post_content": raw[:280],
        }

    print(f"[Node 3] Final structured post:\n  {json.dumps(post_json, indent=2)}\n")

    return {**state, "final_post": post_json}


# ── Build LangGraph ───────────────────────────────────────────────────────────

def build_graph():
    """Builds and compiles the LangGraph state machine."""

    graph = StateGraph(PostState)

    # Add nodes
    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)

    # Add edges
    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()


# ── Main: Run the Engine ──────────────────────────────────────────────────────

if __name__ == "__main__":

    app = build_graph()

    print("=" * 60)
    print("  GRID07 - AUTONOMOUS CONTENT ENGINE")
    print("=" * 60)

    # Run for each bot
    for bot_id, data in BOTS.items():

        print(f"\n{'=' * 60}")
        print(f"  Running engine for: {data['name']} ({bot_id})")
        print(f"{'=' * 60}")

        initial_state: PostState = {
            "bot_id": bot_id,
            "bot_name": data["name"],
            "persona": data["persona"],
            "search_query": "",
            "search_results": "",
            "final_post": {},
        }

        result = app.invoke(initial_state)

        print(f"\n✅ FINAL OUTPUT FOR {data['name'].upper()}:")
        print(json.dumps(result["final_post"], indent=2))
        print("-" * 60)
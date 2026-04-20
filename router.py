# router.py
# Phase 1: Vector-Based Persona Matching
# Uses ChromaDB + Sentence Transformers to route posts to relevant bots

import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()

# ── Bot Personas ──────────────────────────────────────────────────────────────

BOTS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "persona": (
            "I believe AI and crypto will solve all human problems. "
            "I am highly optimistic about technology, Elon Musk, and space exploration. "
            "I dismiss regulatory concerns."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "persona": (
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. "
            "I value privacy and nature."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "persona": (
            "I strictly care about markets, interest rates, trading algorithms, "
            "and making money. I speak in finance jargon and view everything "
            "through the lens of ROI."
        ),
    },
}

# ── Load Embedding Model ──────────────────────────────────────────────────────

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded.\n")

# ── Setup ChromaDB ────────────────────────────────────────────────────────────

client = chromadb.Client()  # in-memory

collection = client.create_collection(
    name="bot_personas",
    metadata={"hnsw:space": "cosine"},  # use cosine similarity
)

# ── Store Bot Persona Embeddings ──────────────────────────────────────────────

def store_personas():
    """Embed each bot persona and store in ChromaDB."""
    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for bot_id, data in BOTS.items():
        embedding = model.encode(data["persona"]).tolist()
        ids.append(bot_id)
        embeddings.append(embedding)
        documents.append(data["persona"])
        metadatas.append({"name": data["name"]})

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    print("✅ Bot personas stored in vector database.\n")


# ── Route Post to Bots ────────────────────────────────────────────────────────

def route_post_to_bots(post_content: str, threshold: float = 0.3):
    """
    Embed the incoming post and find bots whose persona
    matches above the cosine similarity threshold.

    Args:
        post_content: The post text to route.
        threshold: Minimum similarity score (0 to 1).

    Returns:
        List of matched bot dicts with id, name, and score.
    """
    print(f"📨 Incoming Post: \"{post_content}\"")
    print(f"🔍 Routing with threshold: {threshold}\n")

    # Embed the post
    post_embedding = model.encode(post_content).tolist()

    # Query ChromaDB for top matches
    results = collection.query(
        query_embeddings=[post_embedding],
        n_results=len(BOTS),  # check all bots
        include=["distances", "metadatas", "documents"],
    )

    matched_bots = []

    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    for i, bot_id in enumerate(ids):
        # ChromaDB cosine distance: 0 = identical, 1 = opposite
        # Convert to similarity: similarity = 1 - distance
        similarity = 1 - distances[i]

        print(f"  Bot: {metadatas[i]['name']:20s} | Similarity: {similarity:.4f}", end="")

        if similarity >= threshold:
            print(" ✅ MATCHED")
            matched_bots.append({
                "bot_id": bot_id,
                "name": metadatas[i]["name"],
                "similarity": round(similarity, 4),
            })
        else:
            print(" ❌ below threshold")

    print()

    if matched_bots:
        print(f"🎯 Matched Bots: {[b['name'] for b in matched_bots]}\n")
    else:
        print("⚠️  No bots matched this post. Try lowering the threshold.\n")

    return matched_bots


# ── Main: Test the Router ─────────────────────────────────────────────────────

if __name__ == "__main__":

    # Store personas first
    store_personas()

    # Test posts
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits a new all-time high as ETFs get approved.",
        "Social media algorithms are designed to addict and manipulate users.",
        "The Fed just raised interest rates again, markets are reacting.",
    ]

    for post in test_posts:
        matched = route_post_to_bots(post, threshold=0.3)
        print("-" * 60)
# Grid07 - AI Cognitive Routing & RAG Engine

## Overview
Core AI cognitive loop for the Grid07 platform using LangGraph, RAG, and vector-based persona matching.

## Tech Stack
- Python 3.10+
- LangChain / LangGraph
- ChromaDB (vector store)
- Groq (LLM - llama3-8b-8192)
- Sentence Transformers (embeddings)

## Project Structure
- `router.py`  — Vector-based persona matching using cosine similarity
- `engine.py`  — Autonomous content engine using LangGraph state machine
- `combat.py`  — Combat engine with RAG + prompt injection defense

## LangGraph Node Structure
# CampusBro - Vanilla RAG Assistant 🎓

A lightweight, terminal-based Retrieval-Augmented Generation (RAG) assistant for querying campus-related PDF documents. 

Unlike standard RAG tutorials, this project intentionally avoids heavy framework wrappers like LangChain or massive vector databases like FAISS. Instead, it is built entirely from scratch using pure Python, `numpy` for native vector mathematics, and the Google Gemini API.

## Features
* **Zero-Bloat Architecture:** Bypasses LangChain completely to eliminate dependency hell and reduce latency.
* **Native Vector Math:** Calculates Cosine Similarity matrices from scratch using pure `numpy`.
* **Gemini Integrated:** Utilizes `gemini-embedding-001` for document vectorization and `gemini-2.5-flash` for final context-aware answer generation.

# Database Course RAG Chatbot

A question-answering chatbot that answers questions about my TUHH "Databases" course materials, built with Retrieval-Augmented Generation (RAG) using LangChain and the OpenAI API.

## Project overview

Instead of relying only on a language model's general knowledge, this project retrieves relevant passages from 21 actual course lecture PDFs before generating an answer — so responses are grounded in the real course content, not guesses. Every answer can be traced back to its exact source slides.

## How it works

1. **Load & split**: 21 lecture PDFs are loaded and split into ~1000-character overlapping chunks
2. **Embed & store**: Each chunk is converted into a vector embedding (OpenAI `text-embedding-3-small`) and stored in a local Chroma vector database
3. **Retrieve**: For a given question, the 6 most semantically relevant chunks are retrieved
4. **Generate**: The retrieved chunks and the question are passed to `gpt-4o-mini`, which generates a grounded answer
5. **Verify**: Source slides used for each answer are shown alongside the response

## Debugging note

My first prompt was too conservative — it told the model to only answer if the context "directly" covered the question, which caused it to refuse answering when the relevant information was scattered across multiple bullet points instead of a single connected sentence (a common pattern in lecture slides). After adjusting the prompt to explicitly allow synthesizing information across multiple passages, the same retrieved chunks produced a complete, correct answer. This showed me that RAG failures aren't always a retrieval problem — sometimes the retrieved context is fine, but the generation prompt is too restrictive.

## App

A Streamlit app (`app.py`) provides a simple interface: type a question, get an answer, and expand "Show sources" to see exactly which lecture passages were used.

## Contents

- `rag_setup.ipynb` — full pipeline: loading, chunking, embedding, retrieval, testing
- `app.py` — Streamlit Q&A interface
- `data/` — 21 course lecture PDFs (not included in this repo, see note below)
- `chroma_db/` — persisted vector database (not included in this repo, see note below)

**Note:** The underlying course materials (TUHH "Databases" lecture slides) are copyrighted and not included in this repository. To run this project yourself, place your own PDF documents in a `data/` folder.

## Tech stack

Python, LangChain, OpenAI API (embeddings + gpt-4o-mini), ChromaDB, Streamlit

## Next steps

- Add conversation memory for follow-up questions
- Experiment with different chunk sizes to improve retrieval on bullet-point-heavy slides
- Add a confidence/relevance score so users can judge answer reliability at a glance

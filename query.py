# query.py
"""
Multimodal RAG Query Pipeline
- Retrieval using Chroma + CLIP
- Answer generation using GPT-4o (OpenAI SDK v2)
- Shows Baseline (no retrieval) vs RAG (retrieval)
"""

import os
import base64
from dotenv import load_dotenv

from openai import OpenAI
import chromadb

from embeddings.clip_embeddings import embed_text_clip

# -------------------------------------------------------------------
# Load environment and create OpenAI client (SDK v2 syntax)
# -------------------------------------------------------------------
load_dotenv()
client_llm = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------------------------------------------
# Chroma client + collection
# -------------------------------------------------------------------
DB_DIR = "chroma_store"
client_chroma = chromadb.PersistentClient(path=DB_DIR)
collection = client_chroma.get_collection("multimodal_rag")

# -------------------------------------------------------------------
# Utility: load image as base64 for GPT-4o
# -------------------------------------------------------------------
def load_image_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# -------------------------------------------------------------------
# Step 1 — Retrieve top-k chunks using CLIP embedding
# -------------------------------------------------------------------
def retrieve(query: str, k: int = 5):
    query_emb = embed_text_clip(query)

    return collection.query(
        query_embeddings=[query_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )


# -------------------------------------------------------------------
# Step 2 — Build GPT-4o multimodal messages
# -------------------------------------------------------------------
def build_multimodal_messages(user_query: str, results: dict):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a retrieval-augmented assistant.\n"
                "Use ONLY the provided text and images.\n"
                "If the answer cannot be found in the retrieved context, reply: 'I don't know'."
            )
        }
    ]

    blocks = []
    blocks.append({"type": "text", "text": f"Question: {user_query}\n\nContext:\n"})

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    for doc, meta in zip(docs, metas):
        modality = meta.get("modality", "text")

        if modality == "text":
            source = meta.get("source", "unknown")
            page = meta.get("page", "-")
            blocks.append({
                "type": "text",
                "text": f"[Text from {source}, page {page}]:\n{doc}\n"
            })

        elif modality == "image":
            img_path = meta.get("image_path")
            if img_path and os.path.exists(img_path):
                img64 = load_image_base64(img_path)
                blocks.append({
                    "type": "text",
                    "text": f"[Image from {meta.get('source')}, page {meta.get('page', '-')}]"
                })
                blocks.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img64}"}
                })

    blocks.append({
        "type": "text",
        "text": "Answer the question based ONLY on the above context."
    })

    messages.append({
        "role": "user",
        "content": blocks
    })

    return messages


# -------------------------------------------------------------------
# Step 3 — RAG Answer
# -------------------------------------------------------------------
def ask_rag(query: str, k: int = 5):
    results = retrieve(query, k)
    messages = build_multimodal_messages(query, results)

    response = client_llm.chat.completions.create(
        model="gpt-4o",
        messages=messages
    )

    return response.choices[0].message.content


# -------------------------------------------------------------------
# Step 4 — Baseline (no retrieval)
# -------------------------------------------------------------------
def answer_without_rag(query: str):
    response = client_llm.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You have no context. Answer using general knowledge only."},
            {"role": "user", "content": query}
        ]
    )

    return response.choices[0].message.content


# -------------------------------------------------------------------
# Step 5 — CLI interface
# -------------------------------------------------------------------
def main():
    print("📘 Multimodal RAG Query (GPT-4o + CLIP + Chroma)")
    print("Ask a question about your campus documents.")
    print("Press ENTER with no text to exit.\n")

    while True:
        q = input("Your question: ").strip()
        if not q:
            print("Exiting.")
            break

        print("\n--- Baseline (no retrieval) ---")
        try:
            print(answer_without_rag(q))
        except Exception as e:
            print("Baseline error:", e)

        print("\n--- Multimodal RAG ---")
        try:
            print(ask_rag(q))
        except Exception as e:
            print("RAG error:", e)

        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()

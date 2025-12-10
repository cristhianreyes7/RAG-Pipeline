import warnings
warnings.filterwarnings("ignore", message="Using a slow image processor*")

import os
import base64
from dotenv import load_dotenv

from openai import OpenAI
import chromadb

from embeddings.clip_embeddings import embed_text_clip

# -------------------------------------------------------------------
# Load environment and create OpenAI client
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
# Step 2 — Build GPT-4o multimodal messages (hallucination allowed)
# -------------------------------------------------------------------
def build_multimodal_messages(user_query: str, results: dict):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant.\n"
                "Use the provided context if it is relevant.\n"
                "If the context does not contain the answer, you may answer using general knowledge.\n"
                "Do NOT restrict yourself to only the context."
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
        "text": "Answer using the context if it helps, otherwise answer freely."
    })

    messages.append({
        "role": "user",
        "content": blocks
    })

    return messages


# -------------------------------------------------------------------
# Unified Pipeline (RAG first, fall back to hallucination)
# -------------------------------------------------------------------
def answer(query: str, k: int = 5):
    # Retrieval step
    results = retrieve(query, k)
    docs = results.get("documents", [[]])[0]

    rag_relevant = any(doc.strip() for doc in docs)

    if rag_relevant:
        # -------- Use RAG answer --------
        messages = build_multimodal_messages(query, results)
        response = client_llm.chat.completions.create(
            model="gpt-4o",
            messages=messages
        )
        return response.choices[0].message.content, "RAG"

    else:
        # -------- Fall back to baseline + hallucination --------
        response = client_llm.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Answer using general knowledge."},
                {"role": "user", "content": query}
            ]
        )
        return response.choices[0].message.content, "BASELINE"


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------
def main():
   
    while True:
        q = input("Your question: ").strip()
        if not q:
            print("Exiting.")
            break

        answer_text, mode = answer(q)

        print(f"\n--- ANSWER ({mode}) ---")
        print(answer_text)
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()

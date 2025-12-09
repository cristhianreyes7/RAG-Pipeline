# index_document.py
"""
Index documents (PDF text + PDF images + TXT files + standalone images)
using CLIP embeddings. Stores everything into a ChromaDB vector store.

Run:
    python index_document.py
"""

import os
import fitz  # PyMuPDF
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter

from embeddings.clip_embeddings import (
    embed_text_clip,
    embed_image_clip
)

# ----------- Paths ----------- #
DATA_DIR = "rag_data"
DB_DIR = "chroma_store"

os.makedirs(DB_DIR, exist_ok=True)

# Initialize Chroma
client = chromadb.PersistentClient(path=DB_DIR)

collection = client.get_or_create_collection(
    name="multimodal_rag",
    metadata={"hnsw:space": "cosine"}
)

# Text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)

# Global counter for IDs
global_id = 0


def next_id():
    """Generate a unique ID for every stored item."""
    global global_id
    uid = f"item_{global_id}"
    global_id += 1
    return uid


def index_pdf(pdf_path: str):
    print(f"Indexing PDF: {pdf_path}")
    doc = fitz.open(pdf_path)

    for page_num, page in enumerate(doc):

        # --------- Extract TEXT --------- #
        text = page.get_text("text")
        if text.strip():
            chunks = splitter.split_text(text)
            for chunk in chunks:
                emb = embed_text_clip(chunk)

                collection.add(
                    ids=[next_id()],
                    embeddings=[emb],
                    documents=[chunk],
                    metadatas=[{
                        "modality": "text",
                        "page": page_num,
                        "source": os.path.basename(pdf_path)
                    }]
                )

        # --------- Extract IMAGES --------- #
        images = page.get_images(full=True)
        for img_index, img_info in enumerate(images):
            try:
                xref = img_info[0]
                base_img = doc.extract_image(xref)
                image_bytes = base_img["image"]

                image_filename = f"pdf_page_{page_num}_img_{img_index}.png"
                image_path = os.path.join(DATA_DIR, image_filename)

                with open(image_path, "wb") as f:
                    f.write(image_bytes)

                emb = embed_image_clip(image_path)

                collection.add(
                    ids=[next_id()],
                    embeddings=[emb],
                    documents=[f"[IMAGE] {image_filename}"],
                    metadatas=[{
                        "modality": "image",
                        "page": page_num,
                        "image_path": image_path,
                        "source": os.path.basename(pdf_path)
                    }]
                )

            except Exception as e:
                print(f"Error processing image on page {page_num}: {e}")

    doc.close()


def index_text_file(path):
    print(f"Indexing text file: {path}")

    # Handle ANY encoding safely
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    chunks = splitter.split_text(text)

    for chunk in chunks:
        emb = embed_text_clip(chunk)

        collection.add(
            ids=[next_id()],
            embeddings=[emb],
            documents=[chunk],
            metadatas=[{
                "modality": "text",
                "source": os.path.basename(path)
            }]
        )



def run_indexing():
    print("Starting indexing...")

    for file in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, file)

        # ---------- PDFs ----------
        if file.lower().endswith(".pdf"):
            index_pdf(path)
            continue

        # ---------- TXT ----------
        if file.lower().endswith(".txt"):
            index_text_file(path)
            continue

        # ---------- Standalone Images ----------
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            print(f"Indexing standalone image: {file}")

            emb = embed_image_clip(path)

            collection.add(
                ids=[next_id()],
                embeddings=[emb],
                documents=[f"[IMAGE] {file}"],
                metadatas=[{
                    "modality": "image",
                    "source": file,
                    "image_path": path
                }]
            )

    print("Indexing completed.")
    print(f"Total items stored: {collection.count()}")


if __name__ == "__main__":
    run_indexing()

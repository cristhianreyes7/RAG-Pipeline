print("🔍 Testing Python environment...\n")

# Core dependencies
try:
    import langchain
    print("✓ langchain imported successfully")
except Exception as e:
    print("❌ langchain FAILED:", e)

try:
    import chromadb
    print("✓ chromadb imported successfully")
except Exception as e:
    print("❌ chromadb FAILED:", e)

try:
    from chromadb import Client
    print("✓ chromadb Client works")
except Exception as e:
    print("❌ chromadb Client FAILED:", e)

try:
    import hnswlib
    print("✓ hnswlib imported successfully (VECTOR SEARCH OK)")
except Exception as e:
    print("❌ hnswlib FAILED:", e)

try:
    import torch
    print("✓ torch imported successfully")
except Exception as e:
    print("❌ torch FAILED:", e)

try:
    import sentence_transformers
    print("✓ sentence-transformers imported successfully")
except Exception as e:
    print("❌ sentence-transformers FAILED:", e)

try:
    import openai
    print("✓ openai imported successfully")
except Exception as e:
    print("❌ openai FAILED:", e)

try:
    import tiktoken
    print("✓ tiktoken imported successfully")
except Exception as e:
    print("❌ tiktoken FAILED:", e)

print("\n🎉 Dependency test finished.")

import os
os.environ["HF_HUB_OFFLINE"] = "1"


import requests
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

GROQ_API_KEY = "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"  # keep this in .env normally

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(host="localhost", port=6333)

def retrieve(query, k=2):
    query_vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name="economics",
        query=query_vector,
        limit=k
)
    return [r.payload["text"] for r in results.points]

def ask_groq(question, context):
    prompt = f"""Answer using only the context below. If the answer isn't in the context, say so.

Context:
{context}

Question: {question}"""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    return response.json()["choices"][0]["message"]["content"]

# --- Run it ---
query = "how do you fight rising prices?"
chunks = retrieve(query)
context = "\n".join(chunks)
answer = ask_groq(query, context)

print("Retrieved context:\n", context)
print("\nAnswer:\n", answer)
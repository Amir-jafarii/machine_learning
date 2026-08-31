import os
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.environ["GROQ_API_KEY"]

# Setup
model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(host="localhost", port=6333)


# -------------------------
# 1. Retrieve from Qdrant
# -------------------------
def retrieve(query, k=2):

    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name="economics",
        query=query_vector,
        limit=k
    )

    return [
        r.payload["text"]
        for r in results.points
    ]


# -------------------------
# 2. Ask Groq
# -------------------------
def ask_groq(question, context):

    prompt = f"""Answer using only the context below.
If the answer isn't in the context, say so.

Context:
{context}

Question: {question}
"""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "openai/gpt-oss-120b",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
    )

    if response.status_code != 200:
        print("Groq error:")
        print(response.status_code)
        print(response.text)
        return None

    return response.json()["choices"][0]["message"]["content"]
# -------------------------
# 3. Run RAG
# -------------------------
query = "how do you fight rising prices?"

chunks = retrieve(query)

context = "\n".join(chunks)

answer = ask_groq(query, context)

print("Retrieved context:")
print(context)

print("\nAnswer:")
print(answer)
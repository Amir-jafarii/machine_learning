from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

text = "Inflation is a general increase in prices."
embedding = model.encode(text)

print(embedding.shape)
print(embedding[:5])
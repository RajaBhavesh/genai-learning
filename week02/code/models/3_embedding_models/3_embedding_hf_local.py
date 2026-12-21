"""
Embeddings with a Hugging Face model running LOCALLY (free, no API key).

Model: sentence-transformers/all-MiniLM-L6-v2
- Very small (about 90 MB), fast on CPU.
- Fixed output size: 384 numbers per text.
The first run downloads the model; later runs work offline.
"""
from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]

vectors = embedding.embed_documents(documents)

print("Number of vectors:", len(vectors))
print("Length of each vector:", len(vectors[0]))
print(vectors[0][:5], "...")

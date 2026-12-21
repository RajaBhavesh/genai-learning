"""
Embeddings of MANY texts (documents) with Gemini.

- embed_documents(list_of_texts) -> list of vectors, one per text.
"""
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=32,
)

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]

vectors = embedding.embed_documents(documents)

print("Number of vectors:", len(vectors))
print("Length of each vector:", len(vectors[0]))
for doc, vec in zip(documents, vectors):
    print(f"\n{doc}\n{vec[:5]} ...")  # first 5 numbers only, for readability

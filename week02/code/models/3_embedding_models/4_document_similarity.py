"""
Mini semantic search: find the document that best matches a query.

Steps:
1. Convert every document into a vector (embed_documents).
2. Convert the query into a vector with the SAME model (embed_query).
3. Compare the query vector with every document vector using cosine
   similarity (1 = same meaning, 0 = unrelated).
4. The document with the highest score is the answer.

This is the core idea behind RAG (Week 4-5).

Set USE_GEMINI = False to run fully offline with the local Hugging Face model.
"""
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

USE_GEMINI = True

if USE_GEMINI:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        output_dimensionality=300,
    )
else:
    from langchain_huggingface import HuggingFaceEmbeddings
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers.",
]

query = "tell me about bumrah"

doc_vectors = embedding.embed_documents(documents)
query_vector = embedding.embed_query(query)

# cosine_similarity expects 2D inputs: [query_vector] is a list with one vector.
# [0] takes the single row of scores (one score per document).
scores = cosine_similarity([query_vector], doc_vectors)[0]

print("Query:", query, "\n")
for doc, score in sorted(zip(documents, scores), key=lambda x: x[1], reverse=True):
    print(f"{score:.3f}  {doc}")

best_index = scores.argmax()
print("\nBest match:", documents[best_index])
print("Similarity score:", round(float(scores[best_index]), 3))

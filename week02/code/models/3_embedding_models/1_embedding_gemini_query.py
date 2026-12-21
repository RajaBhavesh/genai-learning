"""
Embedding of ONE text (a query) with Gemini.

An embedding is a list of numbers (a vector) that captures the meaning
of a text. Texts with similar meaning get vectors that are close together.

- embed_query(text)      -> one vector (list of floats)
- output_dimensionality  -> length of the vector. Smaller = cheaper to
  store, slightly less precise. The video used dimensions=32 with OpenAI;
  the Gemini equivalent is output_dimensionality.

If the model name gives a 404, run 0_check_setup.py and use a name
from the "embedding models" list.
"""
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=32,
)

vector = embedding.embed_query("Delhi is the capital of India")

print("Vector length:", len(vector))
print(vector)

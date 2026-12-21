"""
Step 0: check the environment before running any model script.

- Prints the installed versions of the main libraries.
- Lists the Gemini models that this API key can use, split into
  chat models (generateContent) and embedding models (embedContent).

Why: model names change often (old names return 404). Run this script
whenever a model name stops working and pick a name from the list.
"""
import os
from importlib.metadata import version, PackageNotFoundError

from dotenv import load_dotenv
from google import genai

load_dotenv()

PACKAGES = [
    "langchain",
    "langchain-core",
    "langchain-google-genai",
    "langchain-huggingface",
    "langchain-ollama",
    "transformers",
    "sentence-transformers",
    "torch",
]

print("=== Installed versions ===")
for pkg in PACKAGES:
    try:
        print(f"{pkg:25} {version(pkg)}")
    except PackageNotFoundError:
        print(f"{pkg:25} NOT INSTALLED")

if not os.getenv("GOOGLE_API_KEY"):
    print("\nGOOGLE_API_KEY not found. Add it to the .env file.")
    raise SystemExit(1)

client = genai.Client()  # reads GOOGLE_API_KEY from the environment

chat_models, embedding_models = [], []
for m in client.models.list():
    actions = m.supported_actions or []
    name = m.name.replace("models/", "")
    if "generateContent" in actions:
        chat_models.append(name)
    if "embedContent" in actions:
        embedding_models.append(name)

print("\n=== Gemini chat models (use in ChatGoogleGenerativeAI) ===")
for name in sorted(chat_models):
    print(" ", name)

print("\n=== Gemini embedding models (use in GoogleGenerativeAIEmbeddings) ===")
for name in sorted(embedding_models):
    print(" ", name)

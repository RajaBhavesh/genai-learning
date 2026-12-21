"""
Chat model with Ollama (free, local, open-source models).

Ollama is an app that downloads and runs open-source models on the laptop.
It is simpler and faster than loading models with transformers.

One-time setup (PowerShell):
    1. Install Ollama from https://ollama.com/download
    2. ollama pull qwen2.5:0.5b      (about 2 GB)
    3. ollama list                  (check the model is there)
Ollama runs in the background on http://localhost:11434.
"""
from langchain_ollama import ChatOllama

model = ChatOllama(
    model="qwen2.5:0.5b",
    temperature=0.7,
    num_predict=200,  # Ollama's name for the max output tokens
)

result = model.invoke("Write a 5 line poem on cricket")

print(result.text)

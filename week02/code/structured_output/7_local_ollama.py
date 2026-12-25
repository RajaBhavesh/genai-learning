"""
Structured output with a small open-source model on the laptop (Ollama).

The video tries TinyLlama through the Hugging Face API and it fails, because
that model has no structured output feature. Ollama solves the format problem
itself: it only lets the model write text that fits the schema.

Correct format does not mean correct content. A 0.5b model is very small, so
compare its answer with the Gemini answer from 4_with_pydantic.py.

Setup: Ollama must be running, and the model must be downloaded once:
    ollama pull qwen2.5:0.5b
"""
from pathlib import Path
from typing import Literal

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

REVIEW = (Path(__file__).parent / "review.txt").read_text(encoding="utf-8")


class Review(BaseModel):
    summary: str = Field(description="A summary of the review in one short sentence")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Overall sentiment of the review"
    )
    name: str = Field(description="Name of the reviewer")


model = ChatOllama(
    model="qwen2.5:0.5b",
    temperature=0,
    num_predict=300,  # stops the model if it keeps writing
)
structured_model = model.with_structured_output(Review, include_raw=True)

# Small models follow an instruction better than plain text alone
result = structured_model.invoke(f"Extract the details of this product review:\n\n{REVIEW}")

if result["parsing_error"]:
    print("Failed:", result["parsing_error"])
    print("Raw answer:", result["raw"].text)
else:
    print(result["parsed"].model_dump_json(indent=2))

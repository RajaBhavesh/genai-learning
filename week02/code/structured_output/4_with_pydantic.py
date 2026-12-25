"""
with_structured_output() + Pydantic. This is the recommended choice in Python.

The result is a Review object, not a dictionary:
- fields are read with a dot: result.sentiment
- wrong values raise an error, and missing optional fields get their default
"""
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

REVIEW = (Path(__file__).parent / "review.txt").read_text(encoding="utf-8")


class Review(BaseModel):
    key_themes: list[str] = Field(description="All key themes discussed in the review")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Overall sentiment of the review"
    )
    pros: Optional[list[str]] = Field(default=None, description="All pros mentioned")
    cons: Optional[list[str]] = Field(default=None, description="All cons mentioned")
    name: Optional[str] = Field(default=None, description="Name of the reviewer")


model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
structured_model = model.with_structured_output(Review)

result = structured_model.invoke(REVIEW)

print("Type:     ", type(result).__name__)
print("Name:     ", result.name)
print("Sentiment:", result.sentiment)

print("\nAs JSON, ready for a file, database or API:")
print(result.model_dump_json(indent=2))

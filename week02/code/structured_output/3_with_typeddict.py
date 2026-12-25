"""
with_structured_output() + TypedDict, in the four stages from the video.

Stage 1: simple TypedDict     - only field names and types
Stage 2: Annotated            - a description tells the model what each field means
Stage 3: Literal              - the model must choose from fixed values
Stage 4: full version         - lists and optional fields (pros, cons, name)

The result is a normal Python dictionary. The values are not validated.

Fix compared to the video: the video writes Annotated[str, "description"].
LangChain reads the second item as the DEFAULT value, so the description is
lost and the field becomes optional. The description must be the third item.

This script makes 4 API calls.
"""
from pathlib import Path
from pprint import pprint
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

REVIEW = (Path(__file__).parent / "review.txt").read_text(encoding="utf-8")


class SimpleReview(TypedDict):
    """Details of a product review."""

    summary: str
    sentiment: str


# Annotated[type, default, description]
# "..." means the field has no default, so it is required.
class AnnotatedReview(TypedDict):
    """Details of a product review."""

    summary: Annotated[str, ..., "A summary of the review in one short sentence"]
    sentiment: Annotated[str, ..., "Overall sentiment of the review"]


class LiteralReview(TypedDict):
    """Details of a product review."""

    summary: Annotated[str, ..., "A summary of the review in one short sentence"]
    sentiment: Annotated[
        Literal["positive", "negative", "neutral"], ..., "Overall sentiment of the review"
    ]


# None as the default makes a field optional: the model may leave it out.
class FullReview(TypedDict):
    """Details of a product review."""

    key_themes: Annotated[list[str], ..., "All key themes discussed in the review"]
    summary: Annotated[str, ..., "A brief summary of the review"]
    sentiment: Annotated[
        Literal["positive", "negative", "neutral"], ..., "Overall sentiment of the review"
    ]
    pros: Annotated[Optional[list[str]], None, "All pros mentioned in the review"]
    cons: Annotated[Optional[list[str]], None, "All cons mentioned in the review"]
    name: Annotated[Optional[str], None, "Name of the reviewer"]


model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

for schema in [SimpleReview, AnnotatedReview, LiteralReview, FullReview]:
    # The schema is attached first, then invoke() is called as usual
    structured_model = model.with_structured_output(schema)
    result = structured_model.invoke(REVIEW)
    print(f"\n=== {schema.__name__} ===")
    pprint(result, sort_dicts=False)

print("\nType of the result:", type(result).__name__)
# .get() is safe here: an optional field can be missing from the dictionary
print("Reviewer:", result.get("name"))

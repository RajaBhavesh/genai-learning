"""
Two useful options of with_structured_output().

method: how the model is asked for the structure
- "json_schema"       the model's own JSON feature (default for Gemini)
- "function_calling"  the schema is sent as a tool; the same idea is used by agents

include_raw=True: returns a dictionary with three keys, so a bad answer does
not stop the program
- raw            the original AIMessage
- parsed         the final object (None if parsing failed)
- parsing_error  the error (None if everything worked)
"""
from typing import Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()


class Feedback(BaseModel):
    summary: str = Field(description="A summary in one short sentence")
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Overall sentiment"
    )


TEXT = "The delivery was late, but the headphones sound great and the price was fair."

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

for method in ["json_schema", "function_calling"]:
    structured_model = model.with_structured_output(
        Feedback, method=method, include_raw=True
    )
    result = structured_model.invoke(TEXT)

    print(f"\n=== {method} ===")
    print("Raw text:     ", result["raw"].text or "(empty)")
    print("Raw tool call:", result["raw"].tool_calls or "(none)")
    if result["parsing_error"]:
        print("Failed:       ", result["parsing_error"])
    else:
        print("Parsed:       ", result["parsed"])

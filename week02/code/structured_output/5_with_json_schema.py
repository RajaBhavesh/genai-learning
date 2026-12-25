"""
with_structured_output() + JSON Schema.

The schema is in review_schema.json. JSON Schema is a standard format, so the
same file can also be used by a JavaScript or Java application.

The result is a dictionary. LangChain does not check the values after the
model answers, so use Pydantic when validation is needed.
"""
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

FOLDER = Path(__file__).parent
REVIEW = (FOLDER / "review.txt").read_text(encoding="utf-8")
SCHEMA = json.loads((FOLDER / "review_schema.json").read_text(encoding="utf-8"))

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
structured_model = model.with_structured_output(SCHEMA)

result = structured_model.invoke(REVIEW)

print("Type:", type(result).__name__)
print(json.dumps(result, indent=2, ensure_ascii=False))

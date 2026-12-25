"""
The three JSON parsers compared on the same answers (no API call).

parser.parse(text) works on any string, so ready-made answers show exactly what
each parser accepts and what it stops.
"""
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="City of the person")


parsers = {
    "Json": JsonOutputParser(),
    "Structured": StructuredOutputParser.from_response_schemas(
        [
            ResponseSchema(name="name", description="Name of the person"),
            ResponseSchema(name="age", description="Age of the person", type="integer"),
            ResponseSchema(name="city", description="City of the person"),
        ]
    ),
    "Pydantic": PydanticOutputParser(pydantic_object=Person),
}

answers = {
    "Correct answer": '{"name": "Raja", "age": 25, "city": "Delhi"}',
    "JSON inside a code block": (
        'Here it is:\n```json\n{"name": "Raja", "age": 25, "city": "Delhi"}\n```'
    ),
    "Age as text": '{"name": "Raja", "age": "25", "city": "Delhi"}',
    "City missing": '{"name": "Raja", "age": 25}',
    "Age is not a number": '{"name": "Raja", "age": "twenty", "city": "Delhi"}',
    "Age below the limit": '{"name": "Raja", "age": 12, "city": "Delhi"}',
    "No JSON at all": "Raja is 25 years old and lives in Delhi.",
}

for label, answer in answers.items():
    print(f"\n{label}")
    for name, parser in parsers.items():
        try:
            print(f"  {name:10} accepted  {parser.parse(answer)!r}")
        except OutputParserException:
            print(f"  {name:10} STOPPED")

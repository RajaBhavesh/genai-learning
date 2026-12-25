"""
StructuredOutputParser: JSON with fixed keys.

Each key is described with a ResponseSchema. The parser raises an error if a
key is missing from the answer.

Limitation: the values are not checked. A number field accepts any text.

In LangChain 1.x this class is in the separate package langchain-classic, which
keeps older features. New code should use PydanticOutputParser (script 5).
"""
import json

from dotenv import load_dotenv
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]
parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

print("Prompt sent to the model:")
print(template.invoke({"topic": "black hole"}).text)

chain = template | model | parser
result = chain.invoke({"topic": "black hole"})

print("\nResult:", type(result).__name__)
print(json.dumps(result, indent=2, ensure_ascii=False))

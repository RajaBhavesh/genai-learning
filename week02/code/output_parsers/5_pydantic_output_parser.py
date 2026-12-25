"""
PydanticOutputParser: fixed keys AND checked values. The recommended parser.

The Pydantic class is used twice:
1. its JSON Schema is written into the prompt
2. the answer is checked against it, and the result is a Person object

This prompt | model | parser pattern is the base for the week 2 hands-on task.
"""
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()


class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="Name of the city the person belongs to")


model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template=(
        "Generate the name, age and city of a fictional {place} person\n"
        "{format_instruction}"
    ),
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

print("Prompt sent to the model:")
print(template.invoke({"place": "Indian"}).text)

chain = template | model | parser

try:
    person = chain.invoke({"place": "Indian"})
except OutputParserException as error:
    print("\nThe answer did not match the schema:", error)
else:
    print("\nResult:", repr(person))
    print("Age next year:", person.age + 1)  # age is a real number
    print("As JSON:", person.model_dump_json())

"""
PydanticOutputParser with a small open-source model on the laptop (Ollama).

The video uses gemma-2-2b through the Hugging Face API. This is the main use of
output parsers: they work with ANY model, because the format is only requested
in the prompt. Nothing forces the model to follow it, so a small model can fail.
The parser then raises an error, and the program can simply try again.

Setup: Ollama must be running, and the model must be downloaded once:
    ollama pull qwen2.5:0.5b
"""
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="Name of the city the person belongs to")


model = ChatOllama(
    model="qwen2.5:0.5b",
    num_predict=300,  # stops the model if it keeps writing
)
parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template=(
        "Generate the name, age and city of a fictional {place} person\n"
        "{format_instruction}"
    ),
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

# The parser is called separately here, so that the raw answer can be printed
chain = template | model

MAX_ATTEMPTS = 5
for attempt in range(1, MAX_ATTEMPTS + 1):
    answer = chain.invoke({"place": "Indian"})
    print(f"\n=== Attempt {attempt}: raw answer ===")
    print(answer.text)
    try:
        person = parser.invoke(answer)
    except OutputParserException:
        print("-> Stopped by the parser: the answer does not match the schema")
    else:
        print("-> Accepted:", repr(person))
        break
else:
    print(f"\nNo correct answer in {MAX_ATTEMPTS} attempts. The model is too small for this.")

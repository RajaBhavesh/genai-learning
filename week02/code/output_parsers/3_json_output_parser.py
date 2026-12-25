"""
JsonOutputParser: returns the answer as Python data (a dictionary or a list).

A parser does two jobs:
1. get_format_instructions() gives a text that asks the model for JSON.
   This text is added to the prompt.
2. After the call, the parser converts the answer text into Python data.

Limitation: the keys are not fixed. The model chooses its own structure, so it
can be different in every run. The script calls the model twice to compare.
"""
import json

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me 5 facts about {topic}\n{format_instruction}",
    input_variables=["topic"],
    # partial_variables are filled now, not when the chain is called
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

print("Prompt sent to the model:")
print(template.invoke({"topic": "black hole"}).text)

chain = template | model | parser

for run in [1, 2]:
    result = chain.invoke({"topic": "black hole"})
    print(f"\n=== Run {run}: {type(result).__name__} ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))

"""
The same task as 1_without_parser.py, WITH StrOutputParser.

StrOutputParser turns the AIMessage into a plain string. The output of one step
is now the right input for the next step, so everything fits into one chain.

This script makes 2 API calls.
"""
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = StrOutputParser()

report_template = PromptTemplate.from_template("Write a detailed report on {topic}")
summary_template = PromptTemplate.from_template(
    "Write a 5 line summary of the following text.\n\n{text}"
)

# The first parser passes the report as a string to summary_template
chain = report_template | model | parser | summary_template | model | parser

summary = chain.invoke({"topic": "black hole"})

print("Is the answer a plain string?", isinstance(summary, str))
print("\nSummary:")
print(summary)

"""
Topic -> detailed report -> 5-line summary, WITHOUT an output parser.

model.invoke() returns an AIMessage: the text plus metadata such as token
counts. The text has to be taken out by hand after every call, so the two
steps cannot be joined into one chain.

Compare this file with 2_str_output_parser.py. This script makes 2 API calls.
"""
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

report_template = PromptTemplate.from_template("Write a detailed report on {topic}")
summary_template = PromptTemplate.from_template(
    "Write a 5 line summary of the following text.\n\n{text}"
)

# Step 1: topic -> report
report_prompt = report_template.invoke({"topic": "black hole"})
report = model.invoke(report_prompt)
print("Type of the answer:", type(report).__name__)
print("Token usage:       ", report.usage_metadata)

# Step 2: report -> summary. ".text" takes only the text out of the AIMessage.
summary_prompt = summary_template.invoke({"text": report.text})
summary = model.invoke(summary_prompt)

print("\nSummary:")
print(summary.text)

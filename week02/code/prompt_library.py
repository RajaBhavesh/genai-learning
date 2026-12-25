"""
Prompt library: ready-made prompts that return JSON.

ticket  few-shot          category and urgency of a customer message
bill    chain-of-thought  total of an order, with the calculation steps

Each entry is a chain: prompt | model | parser.
Use: run("ticket", "My parcel has not arrived.")
"""
from typing import Literal

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# ---------- Prompt 1: ticket (few-shot) ----------

# The answer must have these two fields, with one of these values
class Ticket(BaseModel):
    category: Literal["delivery", "payment", "product"] = Field(description="Type of problem")
    urgency: Literal["low", "medium", "high"] = Field(description="How urgent the problem is")


ticket_parser = PydanticOutputParser(pydantic_object=Ticket)

# Solved examples. Double braces {{ }} become normal braces { } in the prompt
examples = [
    {"message": "I was charged twice for one order.", "answer": '{{"category": "payment", "urgency": "high"}}'},
    {"message": "The shirt colour is a little different from the photo.", "answer": '{{"category": "product", "urgency": "low"}}'},
    {"message": "Can I change my delivery address?", "answer": '{{"category": "delivery", "urgency": "medium"}}'},
]

example_prompt = PromptTemplate.from_template("Message: {message}\nAnswer: {answer}")

ticket_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Find the category and urgency of the customer message.\n{format_instructions}",
    suffix="Message: {text}\nAnswer:",
    input_variables=["text"],
    partial_variables={"format_instructions": ticket_parser.get_format_instructions()},
)


# ---------- Prompt 2: bill (chain-of-thought) ----------

# The answer must have the calculation steps and the total
class Bill(BaseModel):
    steps: list[str] = Field(description="Each calculation step, in order")
    total: float = Field(description="Final amount to pay in rupees")


bill_parser = PydanticOutputParser(pydantic_object=Bill)

# The solved example shows the steps, not only the answer
bill_prompt = PromptTemplate(
    template="""Calculate the bill step by step.
{format_instructions}

Order: 2 notebooks at 50 rupees each and 1 pen at 20 rupees. 10% discount on the items.
Answer: {{"steps": ["Notebooks: 2 x 50 = 100", "Add pen: 100 + 20 = 120", "Discount: 10% of 120 = 12", "Total: 120 - 12 = 108"], "total": 108}}

Order: {text}
Answer:""",
    input_variables=["text"],
    partial_variables={"format_instructions": bill_parser.get_format_instructions()},
)


# ---------- The library ----------

PROMPT_LIBRARY = {
    "ticket": ticket_prompt | model | ticket_parser,
    "bill": bill_prompt | model | bill_parser,
}


def run(name, text):
    """Run one prompt from the library and return the answer as JSON text."""
    result = PROMPT_LIBRARY[name].invoke({"text": text})
    return result.model_dump_json(indent=2)


if __name__ == "__main__":
    print(run("ticket", "The app took my money but the order failed. Please fix it today."))
    print(run("bill", "2 books at 300 rupees each and 4 pens at 25 rupees each. 20% discount on the items. Then add 40 rupees for delivery."))

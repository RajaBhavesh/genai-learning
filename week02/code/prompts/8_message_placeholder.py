"""
MessagesPlaceholder: insert an old conversation into a ChatPromptTemplate.

Example: a customer asked for a refund yesterday and comes back today with
"Where is my refund?". The bot can only answer if the old chat is included.

Bug in the video code: chat_history.txt was read with readlines(), which gives
plain strings. LangChain turns every plain string into a HumanMessage, so the
old AI reply was sent as if the user had said it. chat_history.json stores the
role of each message, so the roles stay correct.
"""
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

HISTORY_FILE = Path(__file__).parent / "chat_history.json"

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chat_template = ChatPromptTemplate(
    [
        ("system", "You are a helpful customer support agent"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{query}"),
    ]
)

# A real app would read this from a database
chat_history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))

prompt = chat_template.invoke(
    {"chat_history": chat_history, "query": "Where is my refund?"}
)

print("=== Final prompt ===")
for message in prompt.messages:
    print(f"[{message.type}] {message.text}")

result = model.invoke(prompt)
print("\n=== Answer ===")
print(result.text)

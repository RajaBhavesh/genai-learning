"""
The three message types in LangChain.

- SystemMessage: sets the role and rules of the model
- HumanMessage:  what the user says
- AIMessage:     what the model answers

Labels matter because the model must know who said what in a conversation.
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

messages = [
    SystemMessage(content="You are a helpful assistant. Answer in 3 sentences."),
    HumanMessage(content="Tell me about LangChain, the Python framework for LLM apps"),
]

result = model.invoke(messages)

# invoke() already returns an AIMessage, so it goes straight into the list
messages.append(result)

for message in messages:
    print(f"[{message.type}] {message.text}\n")

"""
ChatPromptTemplate: a dynamic list of messages.

PromptTemplate     -> one dynamic string
ChatPromptTemplate -> a list of messages with roles, where each can have placeholders

This script makes no API call. It only shows the prompts that are built.
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

values = {"domain": "cricket", "topic": "Dusra"}

# Correct: (role, text) tuples. The placeholders are filled.
chat_template = ChatPromptTemplate(
    [
        ("system", "You are a helpful {domain} expert"),
        ("human", "Explain in simple terms, what is {topic}"),
    ]
)

print("With tuples (correct):")
for message in chat_template.invoke(values).messages:
    print(f"  [{message.type}] {message.text}")

# Common mistake: message objects are treated as finished text,
# so {domain} and {topic} are NOT filled and no error is shown.
wrong_template = ChatPromptTemplate(
    [
        SystemMessage(content="You are a helpful {domain} expert"),
        HumanMessage(content="Explain in simple terms, what is {topic}"),
    ]
)

print("\nWith message objects (placeholders stay empty):")
for message in wrong_template.invoke(values).messages:
    print(f"  [{message.type}] {message.text}")

"""
LLM (text in -> text out) with Gemini.

The video used OpenAI(model="gpt-3.5-turbo-instruct"), which is paid
and the model is retired. Here the same idea runs on the Gemini free tier.

LLM vs Chat model:
- LLM class: input is one plain string, output is one plain string.
- Chat model class: input is a list of messages (system/human/ai),
  output is an AIMessage object.
LangChain now treats the plain LLM classes as legacy. New code should
use chat models (see 2_chat_models/). This file only shows the difference.
"""
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-3.5-flash-lite")

result = llm.invoke("What is the capital of India?")

print(type(result))  # <class 'str'>  -> plain text, no metadata
print(result)

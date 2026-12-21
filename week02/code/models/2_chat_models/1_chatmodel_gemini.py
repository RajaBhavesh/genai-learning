"""
Chat model with Gemini (free tier).

Replaces the OpenAI / Anthropic / Gemini-1.5 scripts from the video.
Only the import and the model name change between providers;
the rest of the code (invoke, .text) stays the same. That is the main
benefit of LangChain's common interface.

Key parameters:
- temperature: 0 = focused and repeatable, higher = more creative.
  Gemini accepts 0.0 to 2.0.
- max_output_tokens: upper limit on the length of the answer.
  (OpenAI calls this max_completion_tokens; Gemini calls it max_output_tokens.)
  Note: gemini-3.5-flash also spends tokens on internal "thinking",
  so a very small limit (like 10 in the video) can return an empty answer.
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=1.5,
    max_output_tokens=1024,
)

result = model.invoke("Write a 5 line poem on cricket")

# result is an AIMessage object, not a plain string
print(type(result))
print(result.text)  # LangChain 1.x: use .text to get the answer text

# Token usage is included in the metadata
print("\nToken usage:", result.usage_metadata)

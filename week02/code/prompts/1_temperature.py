"""
Static prompt + temperature.

The prompt is a fixed string, so the topic can only be changed by editing
the code. This is called a static prompt.

temperature: 0 = more focused, higher = more creative (Gemini: 0.0 to 2.0).

Why gemini-3.5-flash here, when the other scripts use gemini-3.5-flash-lite:
flash-lite ignores the temperature setting and only prints a warning.
If gemini-3.5-flash returns a 503 (busy), wait a minute and run again.
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # reads GOOGLE_API_KEY from .env

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=1.5)

result = model.invoke("Write a 5 line poem on cricket")

print(result.text)

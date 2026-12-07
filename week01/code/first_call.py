from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # .env se GOOGLE_API_KEY padhta hai

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

response = llm.invoke("Explain Generative AI in 2 simple lines.")
print(response.text)
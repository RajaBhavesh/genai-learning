from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # load GOOGLE_API_KEY from .env file

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

response = llm.invoke("Explain Generative AI in 2 simple lines.")
print(response.text)
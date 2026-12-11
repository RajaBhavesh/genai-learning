# Temperature experiment: same prompt at temperature 0 and 1, 3 runs each.
# Goal: see that low temperature gives stable answers and high temperature gives varied answers.
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # loads GOOGLE_API_KEY from .env

PROMPT = "Suggest one creative name for a coffee shop. Reply with the name only."

for temp in [0, 1]:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=temp)
    print(f"\n--- Temperature {temp} ---")
    for run in range(1, 6):
        response = llm.invoke(PROMPT)
        print(f"Run {run}: {response.text}")
"""
Dynamic prompt with PromptTemplate.

{name} is a placeholder. The template stays the same and only the value changes.

Why not a plain f-string?
1. Validation: a missing value gives a clear error before the model is called.
2. Reusable: the template can be saved to a file and loaded in other scripts.
3. LangChain ecosystem: the template can be piped into a model (template | model).
"""
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# from_template() finds the placeholders by itself, so input_variables is not needed
template = PromptTemplate.from_template(
    "Greet this person in 5 languages. The name of the person is {name}"
)

# 1. Fill the placeholder and look at the final prompt
prompt = template.invoke({"name": "Raja"})
print("Final prompt:", prompt.text)

# 2. Send the filled prompt to the model
result = model.invoke(prompt)
print("\nAnswer:\n" + result.text)

# 3. Validation: a missing value is caught before any API call is made
try:
    template.invoke({})
except KeyError as error:
    print("\nMissing value caught:", str(error).split("\\n")[0])

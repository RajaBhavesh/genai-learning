"""
Console chatbot with chat history.

Every API call is stateless: the model remembers nothing from earlier calls.
The fix is to keep all messages in a list and send the whole list every time.

Test it:
    You: Which one is greater, 2 or 0?
    You: Now multiply the bigger number by 10     -> 20, because the history was sent
    You: exit
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chat_history = [SystemMessage(content="You are a helpful AI assistant")]

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        break  # checked first, so "exit" is not saved in the history
    if not user_input:
        continue  # Gemini rejects empty messages

    chat_history.append(HumanMessage(content=user_input))
    result = model.invoke(chat_history)  # the full history, not only the last message
    chat_history.append(result)          # result is already an AIMessage
    print("AI:", result.text)

print("\n=== Chat history ===")
for message in chat_history:
    print(f"[{message.type}] {message.text}")

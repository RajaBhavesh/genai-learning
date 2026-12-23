# CampusX Video 4 – Prompts (rebuilt for LangChain 1.x, free tools only)

The original video code uses LangChain 0.3 and OpenAI (paid). This folder
rebuilds the same examples with the Gemini free tier.

## Files

| File | Shows | Calls Gemini? |
|---|---|---|
| `1_temperature.py` | Static prompt and temperature | Yes |
| `2_prompt_template.py` | Dynamic prompt with `PromptTemplate`, and its validation | Yes |
| `3_prompt_generator.py` | Creates `template.json` (reusable prompt file) | No |
| `4_prompt_ui.py` | Streamlit app: dropdowns fill the prompt | Yes, on button click |
| `5_messages.py` | System, Human and AI messages | Yes |
| `6_chatbot.py` | Console chatbot with chat history | Yes |
| `7_chat_prompt_template.py` | Dynamic list of messages, and a common mistake | No |
| `8_message_placeholder.py` | Old conversation inserted into a new prompt | Yes |
| `chat_history.json` | Sample conversation used by script 8 | – |

## What changed compared to the video

| Video code | Problem today | Replacement here |
|---|---|---|
| `ChatOpenAI()` | Paid | `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` |
| `result.content` | Can be a list of parts in 1.x | `result.text` |
| `template.save("template.json")` | Deprecated, removed in LangChain 2.0 | `dumps(template)` written to the file |
| `load_prompt("template.json")` | Deprecated, removed in LangChain 2.0 | `loads(text, allowed_objects=[PromptTemplate])` |
| `chat_history.txt` read with `readlines()` | Every line becomes a `HumanMessage`, even the AI reply | `chat_history.json` with a role for each message |
| `"exit"` added to the chat history | The history ends with a useless message | `exit` is checked first |
| `AIMessage(content=result.content)` | Not needed, and drops extra data in the reply | `chat_history.append(result)` |
| File names like `"template.json"` | Works only when run from the same folder | `Path(__file__).parent / "template.json"` |
| `temperature` on any model | `gemini-3.5-flash-lite` ignores it | Script 1 uses `gemini-3.5-flash` |

## Setup (PowerShell, inside the genai-learning repo)

```powershell
cd C:\Users\rajan\genai-learning
venv\Scripts\activate
pip install -r week02\code\prompts\requirements.txt
```

`.env` in the repo root must contain `GOOGLE_API_KEY=...` (never commit it).

## Run order

```powershell
python week02\code\prompts\1_temperature.py
python week02\code\prompts\2_prompt_template.py
python week02\code\prompts\3_prompt_generator.py
streamlit run week02\code\prompts\4_prompt_ui.py
python week02\code\prompts\5_messages.py
python week02\code\prompts\6_chatbot.py
python week02\code\prompts\7_chat_prompt_template.py
python week02\code\prompts\8_message_placeholder.py
```

Press `Ctrl + C` in the terminal to stop the Streamlit app. If Streamlit asks
for an email on the first run, press Enter to skip it.

## Common messages

| Message | Meaning | Fix |
|---|---|---|
| `503 UNAVAILABLE` | The Gemini model is busy | Wait a minute and run again |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit reached | Wait and run again |
| `LangChainBetaWarning: The function loads is in beta` | Only a notice; `loads()` is the official replacement for `load_prompt()` | Ignore |
| `missing ScriptRunContext` | `4_prompt_ui.py` was started with `python` | Use `streamlit run` |
| `FileNotFoundError: template.json` | The template file does not exist yet | Run `3_prompt_generator.py` |

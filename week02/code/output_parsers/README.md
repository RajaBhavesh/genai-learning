# CampusX Video 6 – Output Parsers (rebuilt for LangChain 1.x, free tools only)

The original video code uses LangChain 0.3, the Hugging Face API and OpenAI
(paid). This folder rebuilds the same examples with the Gemini free tier and Ollama.

## Files

| File | Shows | Calls |
|---|---|---|
| `1_without_parser.py` | Topic → report → summary, text taken out by hand | Gemini (2 calls) |
| `2_str_output_parser.py` | The same task as one chain with `StrOutputParser` | Gemini (2 calls) |
| `3_json_output_parser.py` | `JsonOutputParser`: JSON, but the keys are not fixed | Gemini (2 calls) |
| `4_structured_output_parser.py` | `StructuredOutputParser`: fixed keys, values not checked | Gemini (1 call) |
| `5_pydantic_output_parser.py` | `PydanticOutputParser`: fixed keys and checked values (recommended) | Gemini (1 call) |
| `6_compare_parsers.py` | The three JSON parsers on the same good and bad answers | Nothing |
| `7_local_ollama.py` | `PydanticOutputParser` with a small local model, with retries | Ollama |

`5_pydantic_output_parser.py` is the base for the week 2 task (`prompt_library.py`).

## What changed compared to the video

| Video code | Problem | Replacement here |
|---|---|---|
| `google/gemma-2-2b-it` through the Hugging Face API | Needs API credits | Gemini free tier, and Ollama in script 7 |
| `ChatOpenAI()` | Paid | `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` |
| `from langchain.output_parsers import StructuredOutputParser` | Not in LangChain 1.x (`ModuleNotFoundError`) | `from langchain_classic.output_parsers import ...` |
| `result.content` | Can be a list of blocks with Gemini | `result.text` |
| `/n` in the summary prompt | Typing mistake: `/n` is sent as normal text | `\n` |

## Setup (PowerShell, inside the genai-learning repo)

```powershell
cd C:\Users\rajan\genai-learning
venv\Scripts\activate
pip install -r week02\code\output_parsers\requirements.txt
```

`.env` in the repo root must contain `GOOGLE_API_KEY=...` (never commit it).

## Run order

Script 6 needs no API key or internet, so it is a good first check.

```powershell
python week02\code\output_parsers\6_compare_parsers.py
python week02\code\output_parsers\1_without_parser.py
python week02\code\output_parsers\2_str_output_parser.py
python week02\code\output_parsers\3_json_output_parser.py
python week02\code\output_parsers\4_structured_output_parser.py
python week02\code\output_parsers\5_pydantic_output_parser.py
python week02\code\output_parsers\7_local_ollama.py
```

## Common messages

| Message | Meaning | Fix |
|---|---|---|
| `No module named 'langchain_classic'` | The package is missing | Run the `pip install` command above |
| `OutputParserException` | The answer did not match the format | Run again; script 7 shows an automatic retry |
| `503 UNAVAILABLE` | The Gemini model is busy | Wait a minute and run again |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit reached | Wait and run again |
| `ConnectError` in script 7 | Ollama is not running | Start the Ollama app |
| `model 'qwen2.5:0.5b' not found` | The model is not downloaded | `ollama pull qwen2.5:0.5b` |

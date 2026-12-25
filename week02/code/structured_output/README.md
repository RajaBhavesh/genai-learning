# CampusX Video 5 – Structured Output (rebuilt for LangChain 1.x, free tools only)

The original video code uses LangChain 0.3 and OpenAI (paid). This folder
rebuilds the same examples with the Gemini free tier and Ollama.

## Files

| File | Shows | Calls |
|---|---|---|
| `1_typeddict_demo.py` | TypedDict basics: type hints only, no checking | Nothing |
| `2_pydantic_demo.py` | Pydantic basics: defaults, coercion, validation, `Field` | Nothing |
| `3_with_typeddict.py` | Structured output with TypedDict, in 4 stages | Gemini (4 calls) |
| `4_with_pydantic.py` | Structured output with Pydantic (recommended) | Gemini (1 call) |
| `5_with_json_schema.py` | Structured output with JSON Schema | Gemini (1 call) |
| `6_method_and_errors.py` | `method` and `include_raw` options | Gemini (2 calls) |
| `7_local_ollama.py` | Structured output with a small local model | Ollama |
| `review.txt` | Sample phone review used by scripts 3, 4, 5 and 7 | – |
| `review_schema.json` | JSON Schema used by script 5 | – |

## What changed compared to the video

| Video code | Problem | Replacement here |
|---|---|---|
| `ChatOpenAI()` | Paid | `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` |
| `Annotated[str, "description"]` in TypedDict | LangChain reads the text as the default value: the description is lost and the field becomes optional | `Annotated[str, ..., "description"]` |
| `Literal["pos", "neg"]`, but the description also says "neutral" | The model can never answer neutral | `"positive"`, `"negative"`, `"neutral"` |
| `json_schema.json` with `"name": "string"` | Not a valid JSON Schema | `{"type": "string"}` form in `review_schema.json` |
| `dict(student)` | Does not convert nested objects | `student.model_dump()` |
| TinyLlama through the Hugging Face API | The model has no structured output feature, so the script fails | `qwen2.5:0.5b` with Ollama |
| The same review pasted in every file | Hard to maintain | One `review.txt` |

## Setup (PowerShell, inside the genai-learning repo)

```powershell
cd C:\Users\rajan\genai-learning
venv\Scripts\activate
pip install -r week02\code\structured_output\requirements.txt
```

`.env` in the repo root must contain `GOOGLE_API_KEY=...` (never commit it).

## Run order

```powershell
python week02\code\structured_output\1_typeddict_demo.py
python week02\code\structured_output\2_pydantic_demo.py
python week02\code\structured_output\3_with_typeddict.py
python week02\code\structured_output\4_with_pydantic.py
python week02\code\structured_output\5_with_json_schema.py
python week02\code\structured_output\6_method_and_errors.py
python week02\code\structured_output\7_local_ollama.py
```

## Common messages

| Message | Meaning | Fix |
|---|---|---|
| `email-validator is not installed` | The Pydantic email extra is missing | Run the `pip install` command above |
| `503 UNAVAILABLE` | The Gemini model is busy | Wait a minute and run again |
| `429 RESOURCE_EXHAUSTED` | Free-tier limit reached | Wait and run again |
| `OutputParserException` | The answer did not match the schema | Run again, or use `include_raw=True` as in script 6 |
| `ConnectError` in script 7 | Ollama is not running | Start the Ollama app |
| `model 'qwen2.5:0.5b' not found` | The model is not downloaded | `ollama pull qwen2.5:0.5b` |

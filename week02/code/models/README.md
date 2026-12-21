# CampusX Video 3 – LangChain Models (rebuilt for LangChain 1.x, free tools only)

The original video code uses LangChain 0.3, OpenAI/Anthropic (paid) and the
free Hugging Face Inference API (now paid). This folder rebuilds the same
examples using only free options: Gemini free tier, local Hugging Face models,
and Ollama.

## Folder structure

```
models/
├── 0_check_setup.py              # versions + list of Gemini models this key can use
├── requirements.txt
├── 1_llms/
│   └── 1_llm_gemini.py           # plain LLM: string in -> string out (legacy style)
├── 2_chat_models/
│   ├── 1_chatmodel_gemini.py     # chat model, temperature, max tokens, usage
│   ├── 2_chatmodel_hf_local.py   # Hugging Face model running on the laptop
│   └── 3_chatmodel_ollama.py     # open-source model through Ollama
└── 3_embedding_models/
    ├── 1_embedding_gemini_query.py
    ├── 2_embedding_gemini_docs.py
    ├── 3_embedding_hf_local.py
    └── 4_document_similarity.py  # mini semantic search with cosine similarity
```

## What changed compared to the video

| Video code | Problem today | Replacement here |
|---|---|---|
| `OpenAI(model="gpt-3.5-turbo-instruct")` | Paid, model retired | `GoogleGenerativeAI(model="gemini-3.5-flash")` |
| `ChatOpenAI`, `ChatAnthropic` | Paid | `ChatGoogleGenerativeAI` (free tier), `ChatOllama` (local) |
| `gemini-1.5-pro` | Model removed (404) | `gemini-3.5-flash`; run `0_check_setup.py` to see valid names |
| `max_completion_tokens` | OpenAI-only name | `max_output_tokens` (Gemini), `num_predict` (Ollama), `max_new_tokens` (HF) |
| `result.content` | Can be a list of parts in 1.x | `result.text` |
| `HuggingFaceEndpoint` (HF API) | 402 Payment Required | `HuggingFacePipeline` running locally |
| `TinyLlama-1.1B-Chat` | Old, weak answers | `Qwen/Qwen2.5-0.5B-Instruct` (smaller and better) |
| `os.environ['HF_HOME']` set after import | Setting is ignored | Set it before importing `langchain_huggingface` |
| HF output repeats the prompt | Default `return_full_text=True` | `return_full_text=False` |
| `temperature` without sampling | Ignored by transformers | `do_sample=True` |
| `OpenAIEmbeddings(dimensions=32)` | Paid | `GoogleGenerativeAIEmbeddings(output_dimensionality=32)` |
| `google-generativeai`, `openai`, `langchain-anthropic` in requirements | Old SDK / not needed | Removed |

## Setup (PowerShell, inside the genai-learning repo)

```powershell
cd C:\Users\rajan\genai-learning
venv\Scripts\activate
pip install -r week02\code\models\requirements.txt
```

- `torch` is a large download (about 200 MB for the CPU version). It is only
  needed for the local Hugging Face scripts.
- `.env` in the repo root must contain `GOOGLE_API_KEY=...` (never commit it).
- For Ollama: install from https://ollama.com/download, then run
  `ollama pull llama3.2:3b`.

## Run order

```powershell
python week02\code\models\0_check_setup.py
python week02\code\models\1_llms\1_llm_gemini.py
python week02\code\models\2_chat_models\1_chatmodel_gemini.py
python week02\code\models\2_chat_models\2_chatmodel_hf_local.py
python week02\code\models\2_chat_models\3_chatmodel_ollama.py
python week02\code\models\3_embedding_models\1_embedding_gemini_query.py
python week02\code\models\3_embedding_models\2_embedding_gemini_docs.py
python week02\code\models\3_embedding_models\3_embedding_hf_local.py
python week02\code\models\3_embedding_models\4_document_similarity.py
```

## Common errors

| Error | Meaning | Fix |
|---|---|---|
| `404 ... model not found` | Model name is old or not available for this key | Run `0_check_setup.py`, pick a name from the list |
| `429 RESOURCE_EXHAUSTED` | Free-tier rate limit hit | Wait a minute and run again |
| `402 Payment Required` (Hugging Face) | Using the paid HF API | Use the local scripts instead |
| Empty Gemini answer | `max_output_tokens` too small (thinking uses tokens) | Increase it (e.g. 1024) |
| `Connection refused` (Ollama) | Ollama app not running | Start Ollama, check with `ollama list` |

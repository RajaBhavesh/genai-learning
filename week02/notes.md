# Week 2 - Notes

Sources covered:
- CampusX Part A (GenAI using LangChain) – Video 2: LangChain Components
- CampusX Part A – Video 4: Prompts
- CampusX Part A – Video 5: Structured Output

Note: The course videos use LangChain 0.3 and OpenAI. The code in this repo uses LangChain 1.x and Gemini (`gemini-3.5-flash`, free tier) through `langchain-google-genai`.

---

## 1. CampusX Video 2 – LangChain Components

### What is LangChain?
LangChain is an open-source framework for developing applications powered by large language models (LLMs).

### Why do we need LangChain? Example app: "Ebook Talk"
- The app stores many PDFs.
- A user opens one PDF (e.g. a Machine Learning book), and it opens with a chat feature.
- The user can then ask things like:
  - "Explain page 5 as if I am 5 years old."
  - "Generate True/False questions on Linear Regression."
  - "Generate notes for Decision Trees."

### How the app works (high-level flow)

```
User query ──► Semantic search on the stored book ──► Relevant pages
                                                         │
User query ─────────────────────────────────────────────┤
                                                         ▼
                        System query = relevant pages + user query
                                                         ▼
                                                   Brain (LLM)
                                                         ▼
                                                   Final answer
```

The LLM never reads the whole book. It only gets the few pages that matter for the question, plus the question itself.

### How does semantic search work?
Semantic search finds text by **meaning**, not by exact keywords. It uses **embeddings**.

- An **embedding** is a list of numbers (a vector) that represents the meaning of a piece of text.
- Every paragraph is converted into a vector. Real embedding models use hundreds or thousands of dimensions; the numbers below are only an illustration.

| Paragraph | Vector (illustration) |
|---|---|
| Paragraph about Virat Kohli | [2, 0.2, ...] |
| Paragraph about Jasprit Bumrah | [3, 4, ...] |
| Paragraph about Rohit Sharma | [5, 6, ...] |

- Query: *"How many runs did Virat Kohli score?"* → converted into a vector with the same embedding model.
- The query vector is compared with all paragraph vectors (commonly with **cosine similarity**).
- The closest vector is the Virat Kohli paragraph, so that paragraph is returned.

> Example: The query "Kohli's batting record" can still match a paragraph that says "VK scored 50 centuries", even though the words are different. That is the benefit of searching by meaning.

### Full pipeline (detailed)

**Upload side (done once per document)**
```
PDF ──upload──► Cloud storage (e.g. AWS S3)
Cloud storage ──► Document Loader ──► PDF text
PDF text ──► Text Splitter ──► Chunk 1, Chunk 2, ... Chunk N
Each chunk ──► Embedding model ──► Vector 1, Vector 2, ... Vector N
Vectors ──► stored in a Vector Store (vector database)
```

**Query side (done for every question)**
```
User query ──► Embedding model ──► Query vector
Query vector ──► Semantic search in the Vector Store ──► Top matching chunks
Top chunks + user query ──► System query (final prompt)
System query ──► LLM ──► Answer
```

Note: Chunks are often smaller than a page (for example a few paragraphs). Page-sized chunks are used above only to keep the example simple.

This design is called **RAG (Retrieval-Augmented Generation)** and is built hands-on in Weeks 4–5.

### Challenges in building this app
1. **Building the "brain"**
   - The brain is an LLM.
   - Large LLMs are too big to host on a normal server or laptop.
   - The companies that build them (Google, OpenAI, Anthropic) host them and offer access through an **API**.
   - So the app calls the API instead of running its own model.
   - Note: Small open-weight models *can* run locally with tools like Ollama (used in Week 6), but they are less capable than the large hosted ones.
2. **Many moving components**
   - Cloud storage, document loader, text splitter, embedding model, vector store, LLM API, and so on.
   - Connecting all of them with custom code is hard.
   - Replacing one component later (e.g. a different LLM or vector database) means rewriting a lot of code.
   - LangChain gives a standard interface for each component, so swapping one is usually a one-line change.

### Benefits of LangChain
| Benefit | Meaning |
|---|---|
| Chains | Connect steps into a pipeline, where the output of one step is the input of the next |
| Model-agnostic development | Same code style for Gemini, OpenAI, Claude, Ollama, etc. |
| Complete ecosystem | Many ready integrations for every component (loaders, splitters, vector stores, LLMs) |
| Memory and state handling | Helps keep the context of a conversation |

### What can be built with LangChain
- Conversational chatbots
- AI knowledge assistants (e.g. a chatbot next to a video or document that answers questions about it)
- AI agents
- Workflow automation
- Summarization and research helpers

### Alternatives to LangChain
- LlamaIndex
- Haystack

---

### The 6 components of LangChain
1. Models
2. Prompts
3. Chains
4. Memory
5. Indexes
6. Agents

### 1) Models
Models are the core interfaces through which an application talks to AI models.

Each provider (OpenAI, Anthropic, Google) has its own API format. Without LangChain, the code is different for each provider. LangChain wraps all of them behind **one common interface**, so the code looks almost the same.

Gemini (used in this repo, LangChain 1.x):
```python
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # reads GOOGLE_API_KEY from .env

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
response = model.invoke("Hi, how are you?")
print(response.text)
```

Switching to another provider only changes the import and the model line, for example:
```python
from langchain_openai import ChatOpenAI           # OpenAI
model = ChatOpenAI(model="gpt-4o")

from langchain_anthropic import ChatAnthropic     # Claude
model = ChatAnthropic(model="claude-sonnet-4-5")
```
The `invoke()` call and the rest of the code stay the same. This is **model-agnostic development**.

Two types of models in LangChain:
| Type | Input → Output | Used for |
|---|---|---|
| Language models (chat models) | Text → Text | Chatbots, summaries, Q&A |
| Embedding models | Text → Vector | Semantic search, RAG |

Note: In LangChain 1.x, `response.text` is the recommended way to read the answer. `response.content` can be a list of parts for newer models.

### 2) Prompts
A prompt is the input given to an LLM. LLM output is very sensitive to the prompt: a small change in wording can change the answer a lot. LangChain provides classes to build prompts in a clean, reusable way.

**(i) Dynamic and reusable prompts – `PromptTemplate`**
```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template("Summarize {topic} in a {emotion} tone.")
print(prompt.format(topic="cricket", emotion="fun"))
# Summarize cricket in a fun tone.
```
The same template can be reused with any values for `{topic}` and `{emotion}`.

**(ii) Role-based prompts – `ChatPromptTemplate`**
```python
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an experienced {profession}."),
    ("human", "Tell me about {topic}."),
])

messages = chat_prompt.format_messages(profession="doctor", topic="fever")
```
- `system` sets the role and rules for the model.
- `human` (or `user`) is the user's message.
- Correction from the video notes: a list of role messages uses `from_messages()`, not `from_template()`. `from_template()` takes a single string.

**(iii) Few-shot prompts – `FewShotPromptTemplate`**
Steps:
1. Write a few examples (input + expected output).
2. Create a template for how one example looks.
3. Build the few-shot prompt that puts the examples before the real question.

```python
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

examples = [
    {"text": "The app keeps crashing.", "label": "Bug"},
    {"text": "Please add dark mode.", "label": "Feature request"},
]

example_prompt = PromptTemplate.from_template("Text: {text}\nLabel: {label}")

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Classify each customer message.",
    suffix="Text: {input}\nLabel:",
    input_variables=["input"],
)

print(few_shot_prompt.format(input="Login button does nothing."))
```
Prompts are covered in depth in Week 2 (MS Lessons 04–05, CampusX Video 4).

### 3) Chains
Chains are the components used to build **pipelines**: the output of one step automatically becomes the input of the next step.

Types of chains:
- **Sequential** – step A → step B → step C
- **Parallel** – several steps run on the same input at the same time, results are combined
- **Conditional** – the next step depends on a condition (e.g. positive vs negative review)

In LangChain 1.x, chains are built with **LCEL (LangChain Expression Language)** using the `|` (pipe) operator:
```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()
print(chain.invoke({"topic": "cricket", "emotion": "fun"}))
```
Old classes like `LLMChain` and `SequentialChain` are legacy and now live in the `langchain-classic` package. Chains and Runnables are covered in Week 3.

### 4) Memory
LLM API calls are **stateless**: every call is independent, and the model does not remember earlier calls.

Example:
| Call | Message | Reply |
|---|---|---|
| 1 | "Who is Narendra Modi?" | "Narendra Modi is the Prime Minister of India." |
| 2 | "How old is he?" | "I'm not sure who you are referring to." |

In call 2, the model does not know that "he" means Narendra Modi, because call 1 was not sent again.

**Fix:** send the earlier messages along with the new one. Memory in LangChain automates this.

Simple idea in code (manual message history):
```python
from langchain_core.messages import HumanMessage

history = [HumanMessage("Who is Narendra Modi?")]
history.append(model.invoke(history))          # store the AI reply
history.append(HumanMessage("How old is he?"))
print(model.invoke(history).text)              # now "he" is understood
```

Memory types shown in the video:
| Type | What it keeps |
|---|---|
| Conversation Buffer Memory | The full chat history |
| Conversation Buffer Window Memory | Only the last *k* messages |
| Summarizer-based Memory | A running summary of older messages (saves tokens) |
| Custom memory | Any custom logic |

Version note: These `Conversation...Memory` classes are legacy in LangChain 1.x (moved to `langchain-classic`). The modern approach is message history, or a **LangGraph checkpointer** for persistent memory. This is covered in Week 3 (multi-turn chat) and Week 7 (LangGraph with SQLite memory).

### 5) Indexes
Indexes connect an application to **external knowledge** such as PDFs, websites or databases.

Four parts of Indexes:
| Part | Job | In the "Ebook Talk" example |
|---|---|---|
| Document Loader | Reads data from a source | Loads the PDF from cloud storage |
| Text Splitter | Breaks text into small chunks | Splits the book into chunks |
| Vector Store | Stores embeddings and searches them | Stores the chunk vectors |
| Retriever | Finds the most relevant chunks for a query | Returns the top matching chunks |

> Example: A general chatbot cannot answer "What is Company XYZ's leave policy?" because it never saw that document. After the policy PDF is loaded, split, embedded and stored, the retriever finds the right section and the LLM answers from it.

Indexes are covered hands-on in Week 4 (CampusX Videos 10–13).

### 6) Agents
An AI agent is a **chatbot that can also take actions**. A normal chatbot only replies with text; an agent can decide which tools to use and use them to finish a task.

> Example: A chatbot can explain how to find cheap flights. An agent with a flight-search tool can actually search for them.

An agent has two key abilities:
1. **Reasoning** – breaking a task into steps (e.g. using Chain-of-Thought or the ReAct pattern: think → act → observe → repeat).
2. **Tool access** – calling external functions or APIs.

Example: an agent with two tools – a **Calculator** and a **Weather API**.

User: *"Multiply today's temperature in Delhi by 3."*

| Step | Agent's thought | Action | Result |
|---|---|---|---|
| 1 | I need Delhi's temperature first | Weather API (input: Delhi) | 20°C |
| 2 | Now multiply it by 3 | Calculator (20 × 3) | 60 |
| 3 | I have the answer | Reply to user | "60" |

In LangChain 1.x, agents are created with `create_agent()` (built on LangGraph). Agents are covered in Week 6.

### Summary: components and where they come in this plan
| Component | One-line meaning | Week |
|---|---|---|
| Models | Common interface to LLMs and embedding models | 1–2 |
| Prompts | Reusable, structured inputs to the LLM | 2 |
| Chains | Pipelines of steps (LCEL `\|`) | 3 |
| Memory | Keeping conversation context | 3, 7 |
| Indexes | Loader, splitter, vector store, retriever | 4–5 |
| Agents | LLM + reasoning + tools | 6–8 |


---

## 3. CampusX Video 4 – Prompts

Code: [`code/prompts/`](code/prompts/)

### What is a prompt?
A prompt is the input instruction or query given to a model to guide its output. Prompts can be **text-based** or **multimodal** (image, sound, video). This section covers text prompts.

### Static vs dynamic prompts
| | Static prompt | Dynamic prompt |
|---|---|---|
| How it is written | Fixed text | Template with placeholders such as `{paper_input}` |
| Who controls the text | The user types everything, or it is fixed in the code | The developer writes the prompt, the user only fills in values |
| Result | Quality depends on what the user types | Same good structure every time |

> Example: a Research Tool that summarizes papers. With a free text box, one user may write "summarize attention paper" and another a full paragraph, so results differ a lot. With dropdowns for paper, style and length, the values are placed into one well-written template.

### `PromptTemplate`
```python
template = PromptTemplate.from_template("Greet {name} in 5 languages")
prompt = template.invoke({"name": "Raja"})
```

Why use it instead of an f-string?
1. **Validation** – a missing value raises a clear error before the model is called.
2. **Reusable** – the template can be saved to a JSON file and loaded in other scripts.
3. **LangChain ecosystem** – it connects directly to a model: `chain = template | model`.

An f-string is filled immediately, on the line where it is written. A template stays empty until `invoke()` is called.

### Messages and chat history
The chatbot was improved in three steps:

| Version | Problem |
|---|---|
| 1. Send only the latest message | No memory. After "Which is greater, 2 or 0?", the message "multiply the bigger number by 10" fails, because the model never sees the first question |
| 2. Send a list of all messages as plain text | It answers 20, but nothing shows who said what |
| 3. Send a list of labelled messages | Works, and the roles are clear |

| Message type | Meaning |
|---|---|
| `SystemMessage` | Role and rules for the model |
| `HumanMessage` | What the user says |
| `AIMessage` | What the model answers |

The model itself still remembers nothing. The complete list is sent again with every call, so long chats use more tokens.

### `ChatPromptTemplate`
| Input to `invoke()` | Static | Dynamic |
|---|---|---|
| Single message | Plain string | `PromptTemplate` |
| List of messages | `SystemMessage`, `HumanMessage`, `AIMessage` | `ChatPromptTemplate` |

```python
chat_template = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert"),
    ("human", "Explain in simple terms, what is {topic}"),
])
```

Common mistake: `SystemMessage(content="... {domain} ...")` inside the template is **not** filled, and no error appears. Placeholders need the `(role, text)` tuple form.

### `MessagesPlaceholder`
A special placeholder inside `ChatPromptTemplate` that inserts a whole list of messages at runtime, usually the old chat history.

> Example: a customer asks for a refund today and returns tomorrow with "Where is my refund?". The old chat is loaded from storage and inserted between the system message and the new question, so the model knows which order is meant.

### Changes from the video (LangChain 0.3 → 1.x)
- `template.save()` and `load_prompt()` are deprecated → `dumps()` and `loads()`.
- The video reads the history from a text file as plain strings. LangChain turns every plain string into a `HumanMessage`, so the AI reply gets the wrong role. The history is stored here as JSON with a role for each message.
- `gemini-3.5-flash-lite` ignores `temperature` ([Gemini docs](https://ai.google.dev/gemini-api/docs/generate-content/whats-new-gemini-3.6)), so the temperature script uses `gemini-3.5-flash`.

---

## 4. CampusX Video 5 – Structured Output

Code: [`code/structured_output/`](code/structured_output/)

### What is structured output?
Structured output means the model answers in a **fixed data format** (for example JSON) instead of free text. Free text is fine for humans. Databases, APIs and other programs need a fixed structure.

> Example: "Create a one-day itinerary for Paris."
> - Free text: "Morning: visit the Eiffel Tower. Afternoon: walk through the Louvre..."
> - Structured: `[{"time": "Morning", "activity": "Visit the Eiffel Tower"}, ...]`

### Why is it needed?
| Use case | Example |
|---|---|
| Data extraction | A job portal reads a resume and saves name, marks and college in a database |
| API building | Product reviews become `topics`, `pros`, `cons` and `sentiment`, served through an API |
| Agents | A calculator tool needs clean numbers, not a sentence |

### Two ways to get it
| Model | Method |
|---|---|
| Supports structured output (Gemini, GPT, Claude) | `with_structured_output()` – this video |
| Does not support it | Output parsers – Video 6 |

```python
structured_model = model.with_structured_output(Review)   # attach the schema first
result = structured_model.invoke(review_text)             # then call as usual
```

Behind the scenes, LangChain converts the class into a JSON Schema and sends it to the model with the request. Field names, types and descriptions all guide the model, so clear descriptions matter.

### Schema option 1: TypedDict
Describes the keys and value types of a dictionary. It is only a hint for the editor. `age: int` still accepts `"25"` without an error.

| Feature | Purpose |
|---|---|
| `Annotated` | Adds a description for the model |
| `Literal["positive", "negative", "neutral"]` | Limits the answer to fixed values |
| `Optional[...]` | The information may be missing |

```python
summary: Annotated[str, ..., "A brief summary of the review"]   # type, default, description
```

Fix compared to the video: with `Annotated[str, "description"]`, LangChain takes the text as the **default value**. The description is lost and the field becomes optional. The description must be the third item. `...` means required, and `None` makes the field optional.

### Schema option 2: Pydantic
A library that **checks** the data when the program runs.

| Feature | Example |
|---|---|
| Default value | `name: str = "Unknown"` |
| Optional field | `age: Optional[int] = None` |
| Coercion (automatic conversion) | `"32"` becomes `32` |
| Built-in validation | `EmailStr` rejects `"abc"` |
| `Field()` | Limits (`gt=0, lt=10`), regex `pattern`, `description` |
| Conversion | `model_dump()` gives a dictionary, `model_dump_json()` gives a JSON string |

The result is an object, so fields are read with a dot: `result.sentiment`.

### Schema option 3: JSON Schema
A standard format written as JSON. The same schema file works in Python, JavaScript, Java and other languages.

### Which one to use
| Feature | TypedDict | Pydantic | JSON Schema |
|---|---|---|---|
| Structure sent to the model | Yes | Yes | Yes |
| Result type | dict | object | dict |
| Values checked after the answer | No | **Yes** | No (see note) |
| Default values filled in | No | **Yes** | No |
| Automatic conversion | No | **Yes** | No |
| Works across languages | No | No | **Yes** |

Default choice in Python: **Pydantic**.

Note: the video marks JSON Schema as "validated". In LangChain, `with_structured_output()` does not check the values when the schema is a dictionary. In a test, a wrong value (`"mixed"` for sentiment) passed through TypedDict and JSON Schema, and only Pydantic stopped it.

### Two useful options
- **`method`** – `"json_schema"` uses the model's own JSON feature and is the default for Gemini. `"function_calling"` sends the schema as a tool, which is the idea behind agents. The older `"json_mode"` name is deprecated for Gemini.
- **`include_raw=True`** – returns `raw`, `parsed` and `parsing_error`, so a wrong answer does not stop the program.

### Correct format is not correct content
A small local model (`qwen2.5:0.5b` in Ollama) returned perfect JSON for the phone review, but wrote "Samsung Galaxy S24 Ultra" as the reviewer's name. The schema controls the shape of the answer, not the truth. Important values still need checking.

### Link to the week 2 task
`prompt_library.py` needs JSON output. The Pydantic class from `4_with_pydantic.py` is the part to reuse: the same class also works with the output parsers of Video 6.

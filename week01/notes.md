# Week 1 – Notes

Sources covered:
- CampusX Part A (GenAI using LangChain) – Lecture 1: GenAI Roadmap for Beginners
- CampusX Part A – Lecture 2: Generative AI using LangChain
- Microsoft Generative AI for Beginners – Lesson 01: Introduction to Generative AI and LLMs
- Microsoft Generative AI for Beginners – Lesson 02: Exploring and Comparing LLMs
- Microsoft Generative AI for Beginners – Lesson 03: Using Generative AI Responsibly

---

## 1. CampusX Lecture 1 – GenAI Roadmap for Beginners

### What is Generative AI?
Generative AI (GenAI) is a type of AI that creates new content (text, images, music or code) by learning patterns from existing data.

Relationship between the fields (nested circles):

```
AI  >  Machine Learning  >  Deep Learning  >  Generative AI
```

> Example: A spam filter is ML (it classifies). ChatGPT writing an email for you is GenAI (it creates).

### Where GenAI has impact
1. Customer support
2. Content creation
3. Education
4. Software development

### Is GenAI successful?
| Question | Answer |
|---|---|
| Does it solve real-world problems? | Yes |
| Is it useful on a daily basis? | Yes |
| Is it impacting the world economy? | Yes |
| Is it creating new jobs? | Yes (e.g. AI Engineer) |
| Is it accessible? | Yes |

### Problems in learning GenAI
- The field moves very fast.
- FOMO among learners.
- No single source to learn from.

### Solution: think in terms of Foundation Models
- **Foundation models** are large, general-purpose models (not built for one task). Examples:
  - **LLM** – Large Language Model (text in, text out).
  - **LMM** – Large Multimodal Model (works with more than one type of data, e.g. text + images).
- GenAI can be studied from two perspectives:
  1. **User perspective** – using foundation models to build applications.
  2. **Builder perspective** – creating and training the foundation models themselves.

| Topic | Perspective |
|---|---|
| Prompt Engineering | User |
| RAG | User |
| AI Agents | User |
| Vector Databases | User |
| RLHF | Builder |
| Pretraining | Builder |
| Quantization | Builder |
| Fine-tuning | Both |

> Example: Writing a better prompt for Gemini is user-side work. Training Gemini itself is builder-side work.

### Builder's roadmap
1. Transformer architecture
2. Types of transformers – encoder-only, decoder-only, encoder-decoder
3. Pretraining – training objectives, tokenization strategies, training strategies, handling challenges
4. Optimization – training optimization, model compression, optimizing inference
5. Fine-tuning – task-specific tuning, instruction tuning, continual pretraining
6. Evaluation
7. Deployment

### User's roadmap
1. Building basic LLM apps – open vs closed source LLMs, LLM APIs, LangChain, Hugging Face, Ollama
2. Prompt engineering, RAG, fine-tuning
3. AI agents, LLMOps, miscellaneous

### Do we need to learn both?
- Builder side → Data Scientists
- User side → Software Developers
- Overlap of both → **AI Engineers**

Approach in the course: both sides are covered in parallel. This 9-week plan focuses mainly on the user side.

---

## 2. CampusX Lecture 2 – Generative AI using LangChain

### What is LangChain?
LangChain is an open-source framework for building LLM-based applications. It provides modular components and end-to-end tools for building apps such as:
- Chatbots
- Question-answering systems
- Retrieval-Augmented Generation (RAG)
- Autonomous agents

### Key points
- Supports all major LLMs (Gemini, OpenAI, Claude, and local models via Ollama).
- Simplifies building LLM-based applications.
- Integrations available for most major tools.
- Open source, free and actively developed.
- Supports all major GenAI use cases.

> Example: Switching from Gemini to an Ollama model in LangChain usually means changing one line (the model class), while the rest of the code stays the same.

### Three parts of LangChain covered in the course
1. Fundamentals
2. RAG
3. Agents

Note: The course videos use LangChain 0.3. This repo uses LangChain 1.x, so some code is adapted.

---

## 3. Microsoft GenAI for Beginners – Lesson 01: Introduction to Generative AI and LLMs

### What is GenAI?
- AI that can generate text, images and other content.
- It democratizes AI: anyone can use it with a plain-language prompt, without knowing a programming language like Java or SQL.
- Uses: writing and understanding reports, writing applications and more, in seconds.

### History: how we got here
Research started in the 1960s. Today, models have human-like abilities such as conversation (e.g. ChatGPT, Microsoft Copilot).

1. **Early AI (typewritten chatbots)** – knowledge base written by experts; answers triggered by keywords in the input. Did not scale well.
2. **Machine Learning (1990s)** – statistical approach to text. Algorithms learn patterns from data without being explicitly programmed. Trained on text–label pairs to classify new text (e.g. the intention of a message).
3. **Neural Networks / Deep Learning** – better hardware allowed more data and more complex computation. RNNs (Recurrent Neural Networks) improved NLP by using the context of a word in a sentence. This powered the virtual assistants of the 2000s.
4. **Generative AI (today)** – a subset of deep learning, built on the **Transformer** architecture.

### Transformer and attention
- The Transformer overcame RNN limits and can take much longer text sequences as input.
- It is based on the **attention mechanism**: each word can look directly at every other word in the input and give more weight to the most relevant ones, even if they are far apart.
- Word order is **not** ignored. The Transformer tracks the position of each word separately (positional encoding).

> Example: In "The cat sat on the mat because **it** was tired", attention helps the model link "it" to "cat", even though the words are not next to each other.

- Most recent GenAI models are **LLMs** built on Transformers.
- They are trained on huge amounts of unlabeled data (books, articles, websites) and can be adapted to many tasks.

### How do LLMs work? (example: GPT = Generative Pre-trained Transformer)

**1. Tokenizer (text → numbers)**
- Models work with numbers, so input text first goes through a tokenizer.
- A **token** is a chunk of text (can be a full word or part of a word).
- Each token is mapped to an integer ID (token index).

> Example: "unbelievable" may be split into tokens like "un" + "believ" + "able", and each piece gets its own number. A rough rule for English: 1 token ≈ 4 characters.

**2. Predicting output tokens**
- Given n input tokens (max n depends on the model), the model predicts **one** next token.
- That token is added to the input, and the process repeats (expanding window) until a full answer is built.
- This is why a response can sometimes stop in the middle of a sentence (it hit the token limit).

**3. Selection process (probability distribution)**
- The model predicts a probability for every possible next token.
- It does not always pick the highest-probability token; some randomness is added.
- So the model is **non-deterministic**: the same input can give different outputs.
- This randomness is controlled by **temperature**.

> Example: Temperature 0 → almost the same answer every time (focused, predictable). Temperature 1 → more varied and creative answers. This will be tested hands-on in `code/temperature_test.py`.

### Limitations of GenAI
- Output is not always correct; creativity can work against it (it may distort reality or be offensive).
- Not truly intelligent: no real critical reasoning or emotional intelligence.
- Not deterministic.
- Not fully trustworthy: it can produce **hallucinations** (made-up facts, wrong references) mixed with correct information, in a confident tone.

Later lessons cover how to reduce these problems (e.g. prompt engineering, RAG).

---

## 4. Microsoft GenAI for Beginners – Lesson 02: Exploring and Comparing LLMs

### Why compare models?
There is no single "best" model. The right choice depends on the task, the data, the budget, the speed needed and where the model is allowed to run. Choosing only by release date or price is a mistake. Compare: task quality, latency (speed), context window, tool use, safety behaviour and total cost.

### Types of models by modality (what goes in and what comes out)
| Type | What it does | Examples |
|---|---|---|
| Speech-to-text | Audio → text | Whisper, gpt-4o-transcribe |
| Image generation | Text → image | GPT Image, Stable Diffusion, Imagen, Flux |
| Text generation | Text → text | GPT-5.x, Claude 4.x, Gemini 3.x, Llama 4, Mistral |
| Multimodal | Accepts more than one input type (text, image, audio, video) | Gemini, Llama 4 Scout / Maverick |

> Example: Turning a meeting recording into minutes needs two steps: a speech-to-text model creates the transcript, then a text model summarises it. The model card always lists the supported input and output types.

### Foundation model vs LLM
A **foundation model** is a model that:
- is trained with self-supervised learning on huge amounts of unlabeled data (no human labelling needed),
- is very large (billions of parameters),
- serves as a base ("foundation") for other models, often through fine-tuning.

An **LLM** is a foundation model that works with language. Not every foundation model is an LLM (an image generation model is also a foundation model).

> Example: GPT-3.5 was the foundation model. Early ChatGPT was a version of it tuned on chat data to be better at conversation. This also shows that a product name (ChatGPT) and the model name underneath (GPT-3.5) are not the same thing.

### Open-weight vs proprietary models
| | Open-weight / open-source | Proprietary |
|---|---|---|
| Model weights | Can be downloaded | Hidden, hosted by the provider |
| Where it runs | Own laptop or own server | Provider's cloud, accessed through an API |
| Strengths | Full control, data stays local, no per-call cost, can be customised | High quality, managed scaling, built-in safety systems, tool integration |
| Weaknesses | Needs hardware and maintenance; licence terms vary | Usage cost and limits, data is sent to the provider, provider terms apply |
| Examples | Llama 4, Mistral, many Hugging Face models | GPT, Gemini, Claude |

Mapping to this program's stack:
- **Gemini API (free tier)** → proprietary model, used as a cloud service.
- **Ollama + Llama / Mistral** → open-weight model, running locally on the laptop.

> Example: A question sent to Gemini leaves the laptop and is processed on Google's servers. The same question sent to a Llama model in Ollama never leaves the laptop.

Note: "open-weight" does not always mean fully open source. Some licences restrict commercial use, so the licence must be checked.

### Models by output: embeddings vs image vs text/code
- **Embedding models** convert text into a list of numbers (a vector) that captures meaning. Texts with similar meaning get vectors that are close together. Used for search, clustering, classification and RAG (Week 4).
- **Image generation models** create or edit images (e.g. fill missing parts, increase resolution, add colour).
- **Text and code generation models** summarise, translate, answer questions, and write or fix code.

> Example: "How do I reset my password?" and "I forgot my login" use different words, but their embeddings are close. This is how semantic search finds the right answer even when keywords do not match.

### Architectures: encoder-only, decoder-only, encoder-decoder
Analogy from the lesson: a team preparing a quiz.

| Type | Role in the analogy | Good at | Examples |
|---|---|---|---|
| Encoder-only | Reviewer – reads and understands | Understanding, classification, search | BERT |
| Decoder-only | Writer – continues from what is already written | Generating text, chat | GPT, Llama |
| Encoder-decoder | Does both – reads input fully, then writes new output | Translation, summarisation | T5, BART |

> Example: Labelling product reviews as positive or negative → an encoder-only model is enough. Writing a reply to the review → decoder-only. Translating English to Hindi → encoder-decoder fits naturally. Most chat LLMs today are decoder-only.

### Service vs model
- **Model** = the core artifact: weights, architecture, tokenizer and configuration.
- **Service** = a product from a provider that wraps one or more models with infrastructure, security, safety filters, billing and an API or UI. Usually pay-as-you-go.

> Example: The Gemini API is a service. `gemini-3.5-flash` is the model inside it. With Ollama, the laptop itself acts as the "service" that runs a downloaded model such as Llama.

### Testing and comparing models
Choosing a model is an iterative process: shortlist models → read the model cards → compare benchmarks → test on own prompts and data → decide. Cloud platforms such as Microsoft Foundry (Azure) offer a model catalog, benchmarks, fine-tuning and deployment in one place. This program uses the same idea with free tools.

> Example: Run the same 5 prompts on `gemini-3.5-flash` and on a local Llama model in Ollama, then compare correctness, speed and output format.

### Improving LLM results: the four options
Start with the cheapest option and move down only when needed.

| Option | Idea | Changes the model? | Effort / cost | Use when |
|---|---|---|---|---|
| 1. Prompt engineering with context | Clear instructions + examples in the prompt | No | Lowest | Always the starting point |
| 2. RAG | Fetch relevant data and add it to the prompt | No | Medium | The model needs private or recent data |
| 3. Fine-tuning | Train the model further on own examples | Yes – new weights | High | A stable format, tone or narrow task; latency matters; many high-quality examples exist |
| 4. Training from scratch | Build a new model from zero | Completely new model | Very high | Rare – only with huge domain data, budget and skills |

**Zero-shot, one-shot, few-shot** (part of prompt engineering):
- Zero-shot – no example: *"Classify this review as positive or negative: 'Delivery was late.'"*
- One-shot – one solved example is given before the question.
- Few-shot – several solved examples are given. More examples usually give more consistent answers.

> RAG example: An LLM does not know a company's internal leave policy. RAG searches the policy document, finds the right paragraph and adds it to the prompt, so the answer is based on the real policy.

> Fine-tuning example: A support team has thousands of past tickets with ideal replies in a fixed format. Fine-tuning a small model on them teaches the format, so long prompts are no longer needed.

Rule of thumb: **facts that change often → RAG. Stable behaviour, format or style → fine-tuning.**


---

## 5. Microsoft GenAI for Beginners – Lesson 03: Using Generative AI Responsibly

### Why responsible AI matters
GenAI creates answers and content without manual steps. This is powerful, but without planning it can harm users, damage a product's reputation and cause wider harm to society. The approach is human-centric: keep the user's best interest first.

### Responsible AI principles (Microsoft)
| Principle | Meaning in simple words |
|---|---|
| Fairness | Treats all people equally, no bias |
| Inclusiveness | Works for a wide and diverse group of users |
| Reliability & Safety | Works correctly and does not cause harm |
| Security & Privacy | Protects data and resists misuse |
| Transparency | Users know it is AI and what it can and cannot do |
| Accountability | People remain responsible for the system's results |

### Main risks
**1. Hallucinations** – content that is nonsensical or factually wrong, often written in a confident tone.
> Example: Asked "Who was the sole survivor of the Titanic?", a model gave a detailed answer naming one person. The question itself is wrong – there were hundreds of survivors. A student could easily accept this answer as fact.

**2. Harmful content** – for example:
- encouraging self-harm or harm to groups,
- hateful or demeaning content,
- help with planning attacks or violence,
- instructions for illegal acts or finding illegal content,
- sexually explicit content.
> Example: An education app for students must block a request for weapon-making instructions, even if it is phrased as a "school project".

**3. Lack of fairness** – output that is biased or reinforces stereotypes about certain groups.
> Example: An image model that always draws a man when asked for "a picture of an engineer" reinforces a stereotype.

### How to use GenAI responsibly: Measure → Mitigate → Operate

**Measure potential harms**
Similar to software testing: prepare a diverse set of realistic prompts that users are likely to send, including tricky ones, and check the outputs.
> Example: For an education product, test prompts on school subjects, historical facts and student life, plus a few that try to get harmful or false answers.

**Mitigate potential harms – four layers**
| Layer | What it means | Example |
|---|---|---|
| Model | Choose the right model for the use case; a smaller or fine-tuned model can reduce risk | A small focused model for an FAQ bot instead of the largest general model |
| Safety system | Filters and checks on the platform that serves the model; detects jailbreaks and bot traffic | Azure AI Content Safety; Gemini API safety settings that block harmful categories |
| Metaprompt & grounding | A system message sets rules and scope; RAG limits answers to trusted sources | *"Answer only from the provided document. If the answer is not there, say 'I don't know'."* |
| User experience (UX) | The interface limits what users can send and clearly states what the AI can and cannot do | A dropdown of allowed topics; a label "AI-generated, may contain mistakes" |

**Evaluate the model** (ongoing): check accuracy, relevance, similarity to expected answers and **groundedness** (is the answer supported by the given source?).

**Operate**
Work with Legal and Security teams to meet regulations. Before launch, have plans for delivery, incident handling and rollback.
> Example: If a chatbot starts giving wrong refund information after an update, a rollback plan switches back to the previous working version quickly.

### Tools
- Azure AI Content Safety – detects harmful text and images through an API.
- Gemini API – has built-in safety settings per harm category.
- LangSmith (Week 8) – tracing and evaluation of LLM apps.

### Responsible AI in this program's setup
- **API keys only in `.env`**, and `.env` is listed in `.gitignore`. Keys never go into code, screenshots or notes.
- **Verify every output.** LLM answers are drafts: facts, numbers and code are checked before use.
- **Low temperature for factual tasks** to reduce random, made-up details.
- **Open-weight models (Ollama) keep data on the laptop**, which is the safer choice for anything sensitive in real projects.

---

## 6. Hands-on: Temperature Experiment

Code: [`code/temperature_test.py`](code/temperature_test.py)

### Goal
Check in practice how the **temperature** setting (Lesson 01) changes the output of an LLM.

### Setup
| Item | Value |
|---|---|
| Model | `gemini-3.5-flash` (Gemini API, free tier) |
| Library | LangChain 1.x + `langchain-google-genai` |
| Prompt | *"Suggest one creative name for a coffee shop. Reply with the name only."* |
| Temperatures tested | 0 and 1 |
| Runs | 5 per temperature (same prompt every time) |

### Results
| Run | Temperature 0 | Temperature 1 |
|---|---|---|
| 1 | The Roasted Quill | Roast & Reverie |
| 2 | Velvet Steam | Solace & Steam |
| 3 | Fable & Foam | Roast & Reverie |
| 4 | Fable & Foam | The Grounded Alchemist |
| 5 | The Velveteen Bean | Paper & Pour |
| **Unique answers** | **4 of 5** | **4 of 5** |

An earlier 3-run trial at temperature 0 gave the same name in 2 of 3 runs.

### Finding
- The expected result was "temperature 0 → the same answer every time". This did **not** happen: temperature 0 still gave 4 different names out of 5.
- In this test, temperature 0 was at most slightly more stable than temperature 1, and in the 5-run test both had the same number of unique answers.
- Reason: Gemini 3.x models "think" internally before answering, and this reasoning step adds its own variation. Google recommends keeping temperature at the default 1.0 for these models.
- So the rule "low temperature = predictable output" is true for older, non-thinking models, but it is **not reliable** for newer reasoning models such as Gemini 3.x.

### Takeaway
- Temperature is a hint, not a guarantee. It must always be tested on the actual model in use.
- For consistent output with modern models, better levers are: a clear prompt, a fixed output format (e.g. JSON, Week 2), and examples in the prompt (few-shot).
- Applications must never assume that the same input will always give the same output.

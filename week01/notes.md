# Week 1 – Notes

Sources covered:
- CampusX Part A (GenAI using LangChain) – Lecture 1: GenAI Roadmap for Beginners
- CampusX Part A – Lecture 2: Generative AI using LangChain
- Microsoft Generative AI for Beginners – Lesson 01: Introduction to Generative AI and LLMs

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

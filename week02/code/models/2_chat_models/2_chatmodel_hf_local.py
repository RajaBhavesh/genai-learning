"""
Chat model from Hugging Face, running LOCALLY on the laptop (free).

Why local: the free Hugging Face Inference API (HuggingFaceEndpoint)
now needs paid credits and returns "402 Payment Required".
Running the model locally avoids that. The first run downloads the model
(about 1 GB) and caches it; later runs load it from disk, no internet needed.

Model: Qwen/Qwen2.5-0.5B-Instruct
- Small (0.5B parameters), runs on CPU, no login or token needed.
- Better answers than TinyLlama (used in the video) at a similar size.
- Expect slower and weaker answers than Gemini. That is normal for a tiny model.
"""
import os

# Optional: choose where models are stored (default: C:\Users\<user>\.cache\huggingface).
# This MUST be set before importing langchain_huggingface / transformers,
# otherwise it is ignored. Uncomment to use another drive.
# os.environ["HF_HOME"] = "D:/huggingface_cache"

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs=dict(
        do_sample=True,          # needed for temperature to have any effect
        temperature=0.5,
        max_new_tokens=100,
        return_full_text=False,  # return only the answer, not the prompt again
    ),
)

# ChatHuggingFace wraps the pipeline and applies the model's chat template,
# so it can be used like any other chat model (invoke with messages).
model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of India?")

print(result.text)

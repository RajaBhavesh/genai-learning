"""
Research Tool: a small Streamlit app that uses a dynamic prompt.

The user only picks values from dropdowns. The full prompt is written by the
developer in template.json, so every request has the same good structure.

Run with streamlit, not with python:
    streamlit run week02\\code\\prompts\\4_prompt_ui.py

Note: the model does not open the paper. It answers from what it learned in
training, so important facts must be checked against the real paper.
"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.load import loads
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

TEMPLATE_FILE = Path(__file__).parent / "template.json"

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# LangChain 1.x: loads() replaces the deprecated load_prompt().
# allowed_objects limits what the file is allowed to create (a safety check).
template = loads(
    TEMPLATE_FILE.read_text(encoding="utf-8"),
    allowed_objects=[PromptTemplate],
)

st.header("Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"],
)

if st.button("Summarize"):
    # The chain fills the template and sends the result to the model in one call
    chain = template | model
    with st.spinner("Summarizing..."):
        result = chain.invoke(
            {
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            }
        )
    st.write(result.text)

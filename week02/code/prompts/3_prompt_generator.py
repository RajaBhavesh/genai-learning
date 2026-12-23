"""
Build the research-paper prompt once and save it to template.json.

4_prompt_ui.py loads this file, so the prompt text and the app code stay separate.
Run this script again after every change to the prompt.

LangChain 1.x: template.save() from the video is deprecated.
dumps() converts the template to a JSON string instead.
"""
from pathlib import Path

from langchain_core.load import dumps
from langchain_core.prompts import PromptTemplate

# Save next to this script, no matter which folder the command is run from
TEMPLATE_FILE = Path(__file__).parent / "template.json"

template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
2. Analogies:
   - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
    input_variables=["paper_input", "style_input", "length_input"],
    validate_template=True,  # error if a placeholder is missing from input_variables
)

TEMPLATE_FILE.write_text(dumps(template, indent=2), encoding="utf-8")

print("Saved:", TEMPLATE_FILE)
print("Placeholders:", template.input_variables)

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
import os

# Load env variables
load_dotenv()

# Initialize model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# User input
topic = input("Enter topic: ")

# JSON parser
parser = JsonOutputParser()

# Prompt
prompt = PromptTemplate(
    template="""
Explain the topic: {topic}

Return the output in JSON format with these keys:
- topic
- explanation
- summary (5 lines)

{format_instruction}
""",
    input_variables=["topic"],
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

# Chain
chain = prompt | model | parser

# Run
result = chain.invoke({
    "topic": topic
})

print("\nStructured Output:\n")
print(result)

print("\nExplanation:\n", result["explanation"])
print("\nSummary:\n", result["summary"])
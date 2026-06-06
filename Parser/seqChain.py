from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

topic = input("Enter topic: ")

# prompts
explain_prompt = PromptTemplate(
    template="Explain {topic}",
    input_variables=["topic"]
)

quiz = PromptTemplate(
    template="Create Quiz of 5 questions on this {topic}",
    input_variables=["topic"]
)

notes=PromptTemplate(
    template='Merge this {explanation} and {quiz_output}',
    input_variables=["explanation","quiz_output"]
)

parser = StrOutputParser()

# parallel chain
parallel_chain = RunnableParallel(
    explanation=explain_prompt | model | parser,
    quiz_output=quiz | model | parser
)

merge_chain= notes | model | parser 
chain= parallel_chain| merge_chain

result = chain.invoke({"topic": topic})

print(result)

chain.get_graph().print_ascii()
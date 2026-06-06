from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# Workflow of this code :
# take input -> model will respond on topic -> summarise in 5 lines

topic = input("Write a topic name : ")

# Prompt Template 1
template1 = PromptTemplate(
    template="Explain {topic}",
    input_variables=["topic"]
)

# Prompt Template 2
template2 = PromptTemplate(
    template="Summarise this text in 5 lines: {response1}",
    input_variables=["response1"]
)

# Output Parser
parser = StrOutputParser()

# Chain --> Most Important 
chain = template1 | model | parser | template2 | model | parser
# iska meaning ==> template1 ko model k andar pass karo, fir jo output 
# aaya use "parser" string me parse/convert krega, 
# fir wahi output apne aap template2 me fit ho jayega , 
# uske baad model call hoga , dubara se "parser" usko string 
# me convert krega 


# 🔎 Print chain graph
chain.get_graph().print_ascii()

# Invoke chain
result = chain.invoke({
    "topic": topic
})

print("\nFinal Summary:\n")
print(result)


from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser , PydanticOutputParser
from pydantic import BaseModel, Field 
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

class Person(BaseModel) : 
    name : str= Field(description='Name of Person')
    age :  int = Field(gt=18, description='Age of person')
    city : str = Field(description='City of person')

# User input
person = input("Enter Person Name : ")
age  = int(input("Enter Person age : "))  #convert in int 
city = input("Enter Person city : ")


# JSON parser
parser = PydanticOutputParser(pydantic_object=Person)

# Prompt
prompt = PromptTemplate(
    template=""" create a joke on {name} having age of {age} who lives in {city} , {format_instruction} """,
    input_variables=["name", "age", "city"],
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

chain = prompt | model | parser 
result = chain.invoke({"name":person, "age":age, "city":city })
print(result)

# chain.get_graph().print_ascii()
chain.get_graph().draw_png("chain.png")
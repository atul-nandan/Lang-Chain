from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

schemas = [
    ResponseSchema(name="name", description="Name of the cricketer"),
    ResponseSchema(name="country", description="Country of the player"),
    ResponseSchema(name="role", description="Role of the player")
]

parser = StructuredOutputParser.from_response_schemas(schemas)

template = PromptTemplate(
    template="Give details about {player}. {format_instructions}",
    input_variables=["player"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({"player": "Rahul Dravid"})

print(result)
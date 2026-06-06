from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader


# loader.load()
loader = PyPDFLoader("Loaders/Communication content.pdf")
documents = loader.load()

for document in documents:
    print(document.metadata)

# loader.lazy_load()
loader = PyPDFLoader("Loaders/Communication content.pdf")
documents = loader.lazy_load()

for document in documents:
    print(document.metadata)

# print(documents)

# from dotenv import load_dotenv
# import os

# load_dotenv()
# model = ChatGroq(
#     model="llama-3.1-8b-instant",
#     api_key=os.getenv("GROQ_API_KEY")
# )

# loader = TextLoader("Loaders/datafile.txt", encoding='utf-8')
# docs=loader.load()
# print(docs)
# print(type(docs)) #type is list
# print(len(docs))  # length is 1
# print(docs[0].page_content) 
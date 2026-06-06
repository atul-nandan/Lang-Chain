from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=50,
    chunk_overlap=10
)

code = """
import math

def add(a, b):
    return a + b

def multiply(a, b):
    return a * b
"""

chunks = splitter.split_text(code)
print("Length of chunks: ", len(chunks))
print("The chunks are : \n")
for chunk in chunks:
    print(chunk)
    print("........")

# Length of chunks:  2
# The chunks are : 

# import math

# def add(a, b):
#     return a + b
# ........
# def multiply(a, b):
#     return a * b
# ........

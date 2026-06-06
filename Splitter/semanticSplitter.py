from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

text = """
Rohit Sharma is an Indian cricketer.
He is famous for scoring double centuries in ODIs.

Python is a programming language.
It is widely used in artificial intelligence.
"""

# HuggingFace embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Semantic splitter
splitter = SemanticChunker(embeddings)

chunks = splitter.split_text(text)

for chunk in chunks:
    print(chunk)
    print("------")
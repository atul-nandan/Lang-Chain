from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled 
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings  
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from dotenv import load_dotenv
import os

load_dotenv()
# print(os.getenv("HUGGINGFACEHUB_API_TOKEN"))

# This code builds a YouTube Q&A system using RAG (Retrieval-Augmented Generation).

# This is a RAG system:
# YouTube Video
#      ↓
# Transcript
#      ↓
# Chunking
#      ↓
# Embeddings
#      ↓
# FAISS (Vector DB)
#      ↓
# User Question
#      ↓
# Similarity Search
#      ↓
# Context
#      ↓
# LLM (Groq)
#      ↓
# Final Answer

# Project flow
# YouTube Video → Transcript → Chunks → Embeddings → Search → LLM Answer

print("─"*50)
print("STEP 1: Fetching transcript from YouTube...")
print("─"*50)
# Step 1 — Indexing (Document Ingestion)
# https://www.youtube.com/watch?v=vJOGC8QJZJQ
video_id = "vJOGC8QJZJQ"  # YouTube video ID

transcript = ""  

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id)
    transcript = " ".join(chunk.text for chunk in transcript_list)
    print("Transcript fetched successfully.")

except TranscriptsDisabled:                        
    print("Transcripts are disabled for this video.")
except Exception as e:
    print("Error fetching transcript:", e)

if not transcript:
    raise SystemExit("No transcript available. Cannot proceed with indexing.")

print("\n" + "─"*50)
print("STEP 2: Splitting transcript into chunks...")
print("─"*50)
# Step 2 — (Text Splitting)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,   
    chunk_overlap=50  
)

chunks = splitter.split_text(transcript)

print("Total Chunks:", len(chunks))

# step 3 => Convert chunks → Documents with metadata ID

print("\n" + "─"*60)
print("STEP 3: Wrapping chunks into LangChain Document objects...")
print("─"*60)

documents = [
    Document(page_content=chunk, metadata={"id": i}) # we can use uuid() also 
    for i, chunk in enumerate(chunks)
]

print(f"  ✔ {len(documents)} Document objects created.")
print(f"  Each Document has: page_content (text) + metadata (id)")
print(f"  Sample → ID: {documents[0].metadata['id']} | Content: \"{documents[0].page_content[:80]}...\"")

# Step 4 — Indexing (Embedding + Vector Store)

# Groq does not support their own Embedding models , but OpenAi does 

print("\n" + "─"*60)
print("STEP 4: Generating embeddings and building FAISS vector store...")
print("─"*60)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(documents, embeddings)

print("Vector store created with", vector_store.index.ntotal, "vectors.")

# sample_doc = vector_store.docstore.search(vector_store.index_to_docstore_id[10])
# print(sample_doc)

# Step 5 — Retrieval (Semantic/Similarity Search)
print("\n" + "─"*60)
print("STEP 5: Running similarity search on the vector store...")
print("─"*60)

# question="What is Langsmith"
question="What is difference between Langsmith and Langchain"
# question="What is difference between Llamaindex and Langchain"

print(f"  Question : \"{question}\"")
print("  Searching for top matching chunks in FAISS...")


results = vector_store.similarity_search(question, kwargs=4)
# print(results)
context = "\n".join([doc.page_content for doc in results])
print(context)

print("\n" + "─"*60)
print("STEP 6: Initializing LLM via Groq API...")
print("─"*60)
print("  Model       : llama-3.1-8b-instant")
print("  Temperature : 0.2  (low = more factual, less creative)")

#step 6 Initialize model - we are setting up our model
model = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)

# step-7 => creating a prompt using PromptTemplate class 

# Prompting becomes important bcoz:
# Forces model to:
# use only given data
# avoid hallucination

print("\n" + "─"*60)
print("STEP 7: Building prompt and querying the LLM...")
print("─"*60)
print("  The prompt instructs the LLM to answer ONLY from the")
print("  retrieved transcript context — this prevents hallucination.")

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)


final_prompt = prompt.invoke({"context": context, "question": question})
response = model.invoke(final_prompt)
print("\n" + "="*60)
print("  FINAL ANSWER")
print("="*60)
print(response.content)

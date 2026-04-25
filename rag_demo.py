import os
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from gpt4all import GPT4All
from PyPDF2 import PdfReader

# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
PDF_FILE = os.getenv("RAG_PDF_FILE", str(BASE_DIR / "docs" / "sample.pdf"))
MODEL_FOLDER = os.getenv("RAG_MODEL_FOLDER", str(BASE_DIR))
MODEL_NAME = os.getenv("RAG_MODEL_NAME", "Llama-3.2-1B-Instruct-Q4_0.gguf")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# -----------------------------
# Load PDF
# -----------------------------
print("Loading PDF...")
if not Path(PDF_FILE).exists():
    raise FileNotFoundError(
        f"PDF not found: {PDF_FILE}. Set RAG_PDF_FILE to your document path."
    )
reader = PdfReader(PDF_FILE)
text = ""
for page in reader.pages:
    text += page.extract_text() or ""

print(f"PDF loaded, length={len(text)} characters.")

# -----------------------------
# Split text into chunks
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)
chunks = text_splitter.split_text(text)
print(f"Text split into {len(chunks)} chunks.")

# -----------------------------
# Generate embeddings
# -----------------------------
print("Loading SentenceTransformer model for embeddings...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings for each chunk...")
embeddings = embed_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)

# -----------------------------
# Build FAISS index
# -----------------------------
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
print(f"FAISS index created with {index.ntotal} vectors.")

# -----------------------------
# Load GPT4All
# -----------------------------
print("Loading GPT4All model...")
llm = GPT4All(
    model_name=MODEL_NAME,
    model_path=MODEL_FOLDER,
    allow_download=False
)

# -----------------------------
# Simple query loop
# -----------------------------
def search_faiss(query, k=3):
    query_emb = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_emb, k)
    results = [chunks[i] for i in indices[0]]
    return results

print("\nReady! Ask questions about the PDF (type 'exit' to quit).")

while True:
    query = input("\nYour question: ")
    if query.lower() in ["exit", "quit"]:
        break

    # Get top 3 relevant chunks
    context_chunks = search_faiss(query, k=3)
    context_text = "\n\n".join(context_chunks)

    # Ask GPT4All
    prompt = f"Answer the question based on the following context:\n\n{context_text}\n\nQuestion: {query}\nAnswer:"
    response = llm.generate(prompt)
    print("\nGPT4All response:\n", response)

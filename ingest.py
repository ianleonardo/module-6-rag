import os
import json
import argparse
import requests
from pypdf import PdfReader
import google.generativeai as genai
import chromadb
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def configure_gemini():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)

class GeminiEmbeddingFunction(chromadb.EmbeddingFunction):
    def __init__(self, model_name):
        self.model_name = model_name

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        configure_gemini()
        response = genai.embed_content(
            model=self.model_name,
            content=input,
            task_type="retrieval_document"
        )
        return response["embedding"]

class OllamaEmbeddingFunction(chromadb.EmbeddingFunction):
    def __init__(self, model_name, host="http://localhost:11434"):
        self.model_name = model_name
        self.host = host

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        embeddings = []
        for text in input:
            try:
                # Try new Ollama /api/embed API
                r = requests.post(
                    f"{self.host}/api/embed", 
                    json={"model": self.model_name, "input": text}, 
                    timeout=15
                )
                if r.status_code == 200:
                    embeddings.append(r.json()["embeddings"][0])
                    continue
            except Exception:
                pass
            
            # Fallback to old /api/embeddings API
            try:
                r = requests.post(
                    f"{self.host}/api/embeddings", 
                    json={"model": self.model_name, "prompt": text}, 
                    timeout=15
                )
                r.raise_for_status()
                embeddings.append(r.json()["embedding"])
            except Exception as e:
                raise RuntimeError(
                    f"Failed to fetch embeddings from local Ollama for model '{self.model_name}'. "
                    f"Ensure Ollama is running at {self.host} and the model is pulled using 'ollama pull {self.model_name}'. "
                    f"Error details: {str(e)}"
                )
        return embeddings

def get_collection_name(embedding_model_name):
    sanitized = embedding_model_name.replace("/", "_").replace(".", "_").replace(":", "_").replace("-", "_")
    return f"guide_{sanitized}"

def get_embedding_function(model_name):
    if model_name.startswith("models/") or "gemini" in model_name.lower():
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set. Gemini embeddings require an API key.")
        return GeminiEmbeddingFunction(model_name)
    else:
        return OllamaEmbeddingFunction(model_name)

def extract_text_from_pdf(pdf_path):
    print(f"Reading PDF from: {pdf_path}...")
    reader = PdfReader(pdf_path)
    text_by_page = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            text_by_page.append((i + 1, text))
    return text_by_page

def chunk_text(text_by_page, chunk_size, chunk_overlap, filename):
    print(f"Chunking {filename} (size: {chunk_size}, overlap: {chunk_overlap})...")
    full_text = ""
    char_to_page = []
    
    for page_num, text in text_by_page:
        cleaned_text = text.replace('\x00', '')
        for char in cleaned_text:
            full_text += char
            char_to_page.append(page_num)
            
    chunks = []
    total_len = len(full_text)
    start = 0
    
    while start < total_len:
        end = min(start + chunk_size, total_len)
        chunk_text_str = full_text[start:end]
        
        if chunk_text_str.strip():
            page_num = char_to_page[start]
            chunks.append({
                "text": chunk_text_str,
                "metadata": {
                    "page": int(page_num),
                    "source": filename
                }
            })
            
        if end == total_len:
            break
            
        start += chunk_size - chunk_overlap
        
    print(f"Created {len(chunks)} chunks for {filename}.")
    return chunks

def ingest_pdf_files(pdf_paths, db_dir, embedding_model=None):
    with open("config.json", "r") as f:
        config = json.load(f)
    
    emb_model = embedding_model or config["embedding_model"]
    
    # Initialize ChromaDB
    print(f"Initializing local ChromaDB at: {db_dir}...")
    client = chromadb.PersistentClient(path=db_dir)
    
    emb_fn = get_embedding_function(emb_model)
    col_name = get_collection_name(emb_model)
    
    print(f"Using embedding model: {emb_model} (collection: {col_name})")
    
    # Get or create collection
    collection = client.get_or_create_collection(
        name=col_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )
    
    # If starting fresh, we can delete the collection first to clear stale data
    # (Optional, but ensures clean ingestion)
    try:
        client.delete_collection(name=col_name)
        collection = client.create_collection(
            name=col_name,
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Cleaned and recreated collection '{col_name}'.")
    except Exception as e:
        print(f"Could not clear collection (might not exist): {e}")

    all_chunks = []
    
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"Warning: File {pdf_path} not found. Skipping.")
            continue
            
        filename = os.path.basename(pdf_path)
        text_by_page = extract_text_from_pdf(pdf_path)
        if not text_by_page:
            print(f"Warning: No text could be extracted from {pdf_path}. Skipping.")
            continue
            
        chunks = chunk_text(
            text_by_page, 
            config["chunk_size"], 
            config["chunk_overlap"],
            filename
        )
        all_chunks.append((pdf_path, chunks))

    if not all_chunks:
        print("No document chunks to ingest.")
        return

    # Ingest chunks
    for pdf_path, chunks in all_chunks:
        filename = os.path.basename(pdf_path)
        sanitized_filename = filename.replace(".", "_").replace("-", "_")
        
        ids = [f"{sanitized_filename}_chunk_{i}" for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        batch_size = 100
        print(f"Uploading {len(chunks)} chunks of {filename} to ChromaDB...")
        for i in range(0, len(chunks), batch_size):
            end_idx = min(i + batch_size, len(chunks))
            collection.upsert(
                ids=ids[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
            
    print("Ingestion completed successfully for all files!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument("--model", type=str, default=None, help="Embedding model override")
    args = parser.parse_args()
    
    with open("config.json", "r") as f:
        config = json.load(f)
        
    pdf_files = [
        "docs/E-Payments User Protection Guidelines With Effect from 16 December 2024.pdf"
    ]
    
    ingest_pdf_files(pdf_files, config["chroma_db_dir"], args.model)

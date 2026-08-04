import os
import time
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

PENDING_DIR = "data/pending"
COMPLETED_DIR = "data/completed"
os.makedirs(PENDING_DIR, exist_ok=True)
os.makedirs(COMPLETED_DIR, exist_ok=True)

# Safe Embeddings (Fixing the Batching Bug)
class SafeGeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

embeddings = SafeGeminiEmbeddings(model="models/gemini-embedding-2")

print("🚀 Background Worker Started!")
print(f"👀 Monitoring '{PENDING_DIR}' for new PDFs...")

while True:
    try:
        # Check for files in pending directory
        pending_files = [f for f in os.listdir(PENDING_DIR) if f.endswith('.pdf')]
        
        for file_name in pending_files:
            pending_path = os.path.join(PENDING_DIR, file_name)
            completed_path = os.path.join(COMPLETED_DIR, file_name)
            
            print(f"\n[📥 INGESTING] Picked up: {file_name}")
            
            # 1. Load PDF
            print("   -> Reading PDF...")
            loader = PyPDFLoader(pending_path)
            pages = loader.load()
            
            # 2. Chunking
            print("   -> Chunking text...")
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(pages)
            
            # 3. Generating Embeddings (The heavy lifting)
            print(f"   -> Generating embeddings for {len(chunks)} chunks (this takes time)...")
            vectorstore = Chroma.from_documents(
                documents=chunks, 
                embedding=embeddings,
                persist_directory="./chroma_db"
            )
            
            # 4. Move to completed
            shutil.move(pending_path, completed_path)
            print(f"[✅ SUCCESS] Processed {file_name} and moved to completed queue.")
            
    except Exception as e:
        print(f"[❌ ERROR] An error occurred: {e}")
        
    # Sleep to prevent high CPU usage (Polling every 5 seconds)
    time.sleep(5)

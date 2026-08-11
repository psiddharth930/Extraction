import os
import time
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pdf2image import convert_from_path
import pytesseract
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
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

print("Connecting to Qdrant Database (Cloud)...")
qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")

if not qdrant_url or not qdrant_api_key:
    print("ERROR: QDRANT_URL and QDRANT_API_KEY must be set in .env")
    exit(1)

qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
vectorstore = QdrantVectorStore(
    client=qdrant_client,
    collection_name="invoices",
    embedding=embeddings,
)

print("Background Worker Started!")
print(f"Monitoring '{PENDING_DIR}' for new PDFs...")

while True:
    try:
        # Check for files in pending directory
        pending_files = [f for f in os.listdir(PENDING_DIR) if f.endswith('.pdf')]
        
        for file_name in pending_files:
            pending_path = os.path.join(PENDING_DIR, file_name)
            completed_path = os.path.join(COMPLETED_DIR, file_name)
            
            print(f"\n[INGESTING] Picked up: {file_name}")
            
            # 1. Load PDF or run OCR
            print("   -> Reading document...")
            loader = PyPDFLoader(pending_path)
            pages = loader.load()
            
            full_text = "\n".join([page.page_content for page in pages]).strip()
            
            # If text is extremely short, it's likely a scanned image inside a PDF.
            if len(full_text) < 50:
                print("   -> [OCR] Scanned document detected! Running OCR...")
                images = convert_from_path(pending_path)
                ocr_text = ""
                for img in images:
                    ocr_text += pytesseract.image_to_string(img) + "\n"
                full_text = ocr_text.strip()
            
            # 2. Document-Level Chunking
            print("   -> Structuring as a single Document-Level Chunk...")
            doc = Document(
                page_content=full_text,
                metadata={
                    "source": "uploaded",
                    "filename": file_name
                }
            )
            chunks = [doc]
            
            # 3. Mark the source file as complete before starting the database write.
            shutil.move(pending_path, completed_path)

            # 4. Generating Embeddings (The heavy lifting)
            print(f"   -> Generating embeddings for {len(chunks)} chunks (this takes time)...")
            vectorstore.add_documents(chunks)
            print(f"[SUCCESS] Processed {file_name} and moved to completed queue.")
            
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
        
    # Sleep to prevent high CPU usage (Polling every 5 seconds)
    time.sleep(5)

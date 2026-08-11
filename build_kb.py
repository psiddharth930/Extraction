import pytesseract
from datasets import load_dataset
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from app import SafeGeminiEmbeddings

# Initialize Embeddings
embeddings = SafeGeminiEmbeddings(model="models/gemini-embedding-2")
import os
from dotenv import load_dotenv
# load_dotenv()

def process_dataset(dataset_name, split, max_docs, source_tag):
    print(f"\n[DOWNLOADING] Dataset: {dataset_name} ({max_docs} docs)...")
    try:
        ds = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset {dataset_name}: {e}")
        return []

    documents = []
    count = 0
    for row in ds:
        if max_docs is not None and count >= max_docs:
            break
        
        # Datasets have different column names for images. Usually 'image'
        if 'image' in row:
            pil_image = row['image']
        else:
            continue # Skip if no image found

        print(f"   -> [OCR] Processing {source_tag} document {count+1}/{max_docs}")
        # Run Tesseract OCR on the PIL Image
        text = pytesseract.image_to_string(pil_image)
        
        if text.strip():
            # Document-Level Chunking: One whole invoice = One Chunk
            doc = Document(
                page_content=text,
                metadata={
                    "source": source_tag,
                    "dataset": dataset_name,
                    "doc_id": f"{source_tag}_{count}"
                }
            )
            documents.append(doc)
            count += 1
            
    return documents

def main():
    print("Starting Knowledge Base Ingestion Pipeline...")
    all_documents = []
    
    # Dataset 1: FUNSD (Invoice/Form dataset)
    # Processing the entire dataset
    funsd_docs = process_dataset("nielsr/funsd", split="train", max_docs=None, source_tag="knowledge_base_funsd")
    all_documents.extend(funsd_docs)
    
    # Dataset 2: CORD (Receipt dataset)
    cord_docs = process_dataset("naver-clova-ix/cord-v2", split="train", max_docs=None, source_tag="knowledge_base_cord")
    all_documents.extend(cord_docs)

    if not all_documents:
        print("No documents extracted. Exiting.")
        return

    print(f"\n[DATABASE] Ingesting {len(all_documents)} historical documents into Qdrant...")
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_url or not qdrant_api_key:
        print("Error: QDRANT_URL or QDRANT_API_KEY not set in .env")
        return
        
    vectorstore = QdrantVectorStore.from_documents(
        documents=all_documents,
        embedding=embeddings,
        url=qdrant_url,
        api_key=qdrant_api_key,
        collection_name="invoices",
        timeout=60,
        batch_size=32
    )
    
    print("Knowledge Base Successfully Built!")

if __name__ == "__main__":
    main()

# Enterprise PDF Digitization & RAG Pipeline

A Streamlit-based web application demonstrating a dual-pipeline architecture for processing unstructured PDF documents. This project was built to showcase enterprise-grade AI ingestion, structured data extraction, and Retrieval-Augmented Generation (RAG) search capabilities.

## Architecture & Engineering Decisions

During the development of this project, several key architectural decisions were made to mimic real-world, large-scale enterprise environments.

### 1. Dual-Pipeline Processing
Instead of just building a standard chatbot, this app routes data into two distinct pipelines:
- **Global Extraction (JSON):** The entire document is analyzed to dynamically extract all key-value pairs into structured JSON. In a production environment, this data would be ingested into a relational database (like PostgreSQL) for analytics.
- **Semantic Search (RAG):** The document is chunked and embedded into a Vector Database. This allows employees to ask natural language questions (e.g., "Does this invoice include any hardware items that come with a warranty?") without needing to write complex SQL queries.

### 2. Asynchronous Queue Processing (Decoupled Architecture)
To prevent the web browser from freezing when users upload massive documents, the application is strictly decoupled:
- **Ingestion (`app.py`):** The Streamlit app acts only as the UI, dumping uploaded PDFs into a file-based queue (`data/pending/`) and returning immediately.
- **Background Worker (`worker.py`):** A constantly running background script monitors the queue, generates the embeddings asynchronously, updates the database, and moves the document to `data/completed/`.

### 3. Ensemble Hybrid Search (Overcoming LLM Limitations)
Standard dense vector search struggles to find exact alphanumeric strings (like "Invoice #INV-3337"). 
- **The Fix:** We implemented LangChain's `EnsembleRetriever`. It simultaneously queries a traditional BM25 keyword index (for exact string matching) and the Qdrant vector store (for semantic meaning), merging and re-ranking the best results. This ensures the RAG chatbot never misses exact IDs.

### 4. Persistent Storage & Stateful UI
- **Stateful Chat:** The Streamlit application leverages `st.session_state` to maintain a persistent chat history and preserve extracted JSON tables, preventing the UI from wiping data when the user interacts with it.
- **Cloud Vector Database:** The system now connects directly to Qdrant Cloud using environment credentials (`QDRANT_URL` and `QDRANT_API_KEY`), ensuring enterprise-grade scale and completely eliminating concurrent file-locking issues found in local databases.

### 5. Overcoming SDK Batching Bugs (OOP)
A known bug exists in the `langchain-google-genai` SDK where batching texts to the Gemini embedding API causes an `IndexError` due to dropped chunks.
- **The Fix:** We utilized Object-Oriented Programming (OOP) to create a `SafeGeminiEmbeddings` subclass that overrides the `embed_documents` method. By forcing the system to process chunks iteratively rather than in a buggy batch, we ensured 100% reliability while maintaining a pure Gemini tech stack.

---

## Setup & Installation

### Prerequisites
- Python 3.9 or higher
- A Google Gemini API Key (get one from [Google AI Studio](https://aistudio.google.com/))

### Mac / Linux Installation

1. **Clone the repository and navigate to the project directory:**
   ```bash
   git clone <your-repo-link>
   cd Extraction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Environment Variables:**
   Create a `.env` file in the root directory (or rename the existing placeholder) and add your keys. You will need a free Qdrant Cloud account (cloud.qdrant.io):
   ```bash
   GOOGLE_API_KEY="your_actual_api_key_here"
   QDRANT_URL="https://your-cluster-url.qdrant.io:6333"
   QDRANT_API_KEY="your_qdrant_api_key_here"
   ```

5. **Run the Background Worker (The Decoupled Queue):**
   Open a separate terminal, navigate to the project directory, and activate the virtual environment. Then run:
   ```bash
   python worker.py
   ```
   *This script runs endlessly, monitoring the queue and generating AI embeddings asynchronously.*

6. **Build the Initial Knowledge Base (Optional):**
   To populate your Qdrant Cloud cluster with historical data (the CORD dataset), run:
   ```bash
   python build_kb.py
   ```

7. **Run the Web Application:**
   In your original terminal, run:
   ```bash
   streamlit run app.py
   ```

### Windows Installation

1. **Clone the repository and navigate to the project directory:**
   ```cmd
   git clone <your-repo-link>
   cd Extraction
   ```

2. **Create and activate a virtual environment:**
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install the required dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

4. **Configure your Environment Variables:**
   Create a `.env` file in the root directory and add your keys. You will need a free Qdrant Cloud account (cloud.qdrant.io):
   ```text
   GOOGLE_API_KEY="your_actual_api_key_here"
   QDRANT_URL="https://your-cluster-url.qdrant.io:6333"
   QDRANT_API_KEY="your_qdrant_api_key_here"
   ```

5. **Run the Background Worker (The Decoupled Queue):**
   Open a separate command prompt, navigate to the project directory, and activate the virtual environment. Then run:
   ```cmd
   python worker.py
   ```
   *This script runs endlessly, monitoring the queue and generating AI embeddings asynchronously.*

6. **Build the Initial Knowledge Base (Optional):**
   To populate your Qdrant Cloud cluster with historical data (the CORD dataset), run:
   ```cmd
   python build_kb.py
   ```

7. **Run the Web Application:**
   In your original command prompt, run:
   ```cmd
   streamlit run app.py
   ```

---

## Project Structure
- `app.py`: The web server. Handles the UI and acts as the ingestion point, dumping files into the queue.
- `worker.py`: The asynchronous background service. Processes queued files, generates embeddings, and updates the database.
- `requirements.txt`: Python dependencies.
- `data/pending/`: The file-based Message Queue for unprocessed documents.
- `data/completed/`: Storage for fully processed documents.
- `build_kb.py`: Utility script to download the CORD dataset and bulk-upload it to the Qdrant Cloud knowledge base.
- `.gitignore`: Configured to protect API keys (`.env`) and prevent committing heavy database files.

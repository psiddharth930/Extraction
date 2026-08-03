# Enterprise PDF Digitization & RAG Pipeline

A Streamlit-based web application demonstrating a dual-pipeline architecture for processing unstructured PDF documents. This project was built to showcase enterprise-grade AI ingestion, structured data extraction, and Retrieval-Augmented Generation (RAG) search capabilities.

## Architecture & Engineering Decisions

During the development of this project, several key architectural decisions were made to mimic real-world, large-scale enterprise environments.

### 1. Dual-Pipeline Processing
Instead of just building a standard chatbot, this app routes data into two distinct pipelines:
- **Global Extraction (JSON):** The entire document is analyzed to dynamically extract all key-value pairs into structured JSON. In a production environment, this data would be ingested into a relational database (like PostgreSQL) for analytics.
- **Semantic Search (RAG):** The document is chunked and embedded into a Vector Database. This allows employees to ask natural language questions (e.g., "What does clause 5 state?") without needing to write complex SQL queries.

### 2. Persistent Local Storage (Simulating Object Storage)
Enterprise systems do not store millions of PDFs in memory or inside SQL BLOBs. 
- **Object Storage Simulation:** Uploaded PDFs are permanently written to a local `data/` directory, simulating an Object Storage bucket (like AWS S3 or on-premise MinIO).
- **Persistent Vectors:** The ChromaDB instance is explicitly configured with `persist_directory="./chroma_db"` to ensure vector data survives server restarts.

### 3. Overcoming SDK Batching Bugs (OOP)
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

4. **Configure your API Key:**
   Create a `.env` file in the root directory (or rename the existing placeholder) and add your key:
   ```bash
   GOOGLE_API_KEY="your_actual_api_key_here"
   ```

5. **Run the Application:**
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

4. **Configure your API Key:**
   Create a `.env` file in the root directory and add your key:
   ```text
   GOOGLE_API_KEY="your_actual_api_key_here"
   ```

5. **Run the Application:**
   ```cmd
   streamlit run app.py
   ```

---

## Project Structure
- `app.py`: The core Streamlit application handling UI, Extraction, and RAG logic.
- `requirements.txt`: Python dependencies.
- `data/`: The local directory where uploaded PDFs are permanently stored.
- `chroma_db/`: The persistent local storage for the Vector Database.
- `.gitignore`: Configured to protect API keys (`.env`) and prevent committing heavy database files.

import os
import tempfile
import json
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Load environment variables (API Key)
load_dotenv()

st.set_page_config(page_title="PDF Data Extractor & QA", layout="wide")
st.title("📄 PDF Key-Value Extractor & AI Chat (Gemini)")

# Check if API key is provided
if not os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY") == "your_api_key_here":
    st.warning("⚠️ Please open the `.env` file in the Extraction folder and paste your GOOGLE_API_KEY to start.")
    st.stop()

# Bug Fix: The GoogleGenerativeAIEmbeddings class has a bug with batch processing in ChromaDB.
# We create a simple subclass to process chunks one-by-one to avoid the IndexError.
class SafeGeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

# Initialize Gemini LLM and Embeddings
@st.cache_resource
def get_llm_and_embeddings():
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)
    embeddings = SafeGeminiEmbeddings(model="models/gemini-embedding-2")
    return llm, embeddings

llm, embeddings = get_llm_and_embeddings()

# Ensure data directory exists
data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

# Sidebar for file upload or selection
with st.sidebar:
    st.header("Document Management")
    
    # Check for existing files
    existing_files = [f for f in os.listdir(data_dir) if f.endswith('.pdf')]
    
    selected_file = None
    if existing_files:
        selected_file = st.selectbox("Select a previously uploaded file:", ["-- Select --"] + existing_files)
    
    st.divider()
    uploaded_file = st.file_uploader("Or upload a new PDF file:", type=["pdf"])

# Determine which file to process
file_path_to_process = None

if uploaded_file is not None:
    # Save new file
    file_path_to_process = os.path.join(data_dir, uploaded_file.name)
    with open(file_path_to_process, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success("New file saved!")
elif selected_file and selected_file != "-- Select --":
    # Use existing file
    file_path_to_process = os.path.join(data_dir, selected_file)

if file_path_to_process:
    with st.spinner("Parsing PDF..."):
        # Load PDF
        loader = PyPDFLoader(file_path_to_process)
        pages = loader.load()
        full_text = "\n".join([page.page_content for page in pages])

    # ---------------------------------------------------------
    # FEATURE 1: Global Key-Value Extraction
    # ---------------------------------------------------------
    st.subheader("📊 Extracted Data")
    
    # We use a JSON Output parser to force Gemini to return a clean dictionary
    json_parser = JsonOutputParser()
    
    extract_prompt = PromptTemplate(
        template="""
        You are an expert data extraction algorithm.
        Analyze the following text and extract every piece of useful information as a key-value pair.
        Return the result strictly as a JSON object where the keys are the field names and the values are the extracted data.
        Do not wrap the JSON in markdown blocks (like ```json), just output the raw JSON dictionary.
        
        TEXT:
        {text}
        
        JSON OUTPUT:
        """,
        input_variables=["text"]
    )
    
    # Using chain pipeline
    extraction_chain = extract_prompt | llm | json_parser
    
    if st.button("Extract All Key-Value Pairs"):
        with st.spinner("Extracting data (this may take a moment)..."):
            try:
                # If the text is massive, this might hit context limits, but Gemini 1.5 Flash has a 1M token window!
                extracted_data = extraction_chain.invoke({"text": full_text})
                st.write("### Results")
                tab1, tab2 = st.tabs(["📊 Formatted Table", "💻 Raw JSON"])
                
                with tab1:
                    if isinstance(extracted_data, dict):
                        st.table([{"Key": k, "Value": v} for k, v in extracted_data.items()])
                    else:
                        st.write("Could not parse as a dictionary.")
                
                with tab2:
                    st.json(extracted_data)
            except Exception as e:
                st.error(f"Failed to extract data. Error: {e}")

    st.divider()

    # ---------------------------------------------------------
    # FEATURE 2: RAG (Vector Database Q&A)
    # ---------------------------------------------------------
    st.subheader("💬 Ask questions about the document")
    
    # Process for RAG
    with st.spinner("Building Vector Database for Q&A..."):
        if "vector_db" not in st.session_state:
            # Chunk the document
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(pages)
            
            # Embed and store in ChromaDB (persisted locally)
            vectorstore = Chroma.from_documents(
                documents=chunks, 
                embedding=embeddings,
                persist_directory="./chroma_db"
            )
            st.session_state.vector_db = vectorstore
            st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            
            st.success("Vector Database created successfully!")

    # Chat interface
    user_query = st.text_input("Ask a specific question (e.g., 'What is the total amount?' or 'Why was this rejected?'):")
    
    if user_query:
        with st.spinner("Searching document..."):
            qa_prompt = ChatPromptTemplate.from_template("""
            Answer the following question based only on the provided context:
            
            <context>
            {context}
            </context>
            
            Question: {input}
            """)
            
            document_chain = create_stuff_documents_chain(llm, qa_prompt)
            retrieval_chain = create_retrieval_chain(st.session_state.retriever, document_chain)
            
            response = retrieval_chain.invoke({"input": user_query})
            st.write("### Answer")
            st.info(response["answer"])

    st.success(f"Working with file `{file_path_to_process}`. Database persisted at `./chroma_db/`")

else:
    st.info("Upload a PDF to get started.")

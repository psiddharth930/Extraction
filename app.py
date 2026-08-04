import os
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
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

load_dotenv()

st.set_page_config(page_title="PDF Data Extractor & QA", layout="wide")
st.title("📄 PDF Key-Value Extractor & AI Chat (Gemini)")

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

# Ensure data directories exist
pending_dir = "data/pending"
completed_dir = "data/completed"
os.makedirs(pending_dir, exist_ok=True)
os.makedirs(completed_dir, exist_ok=True)

# Sidebar for file upload or selection
with st.sidebar:
    st.header("Document Management")
    
    # Check for existing completed files
    existing_files = [f for f in os.listdir(completed_dir) if f.endswith('.pdf')]
    
    selected_file = None
    if existing_files:
        selected_file = st.selectbox("Select a previously uploaded file:", ["-- Select --"] + existing_files)
    
    st.divider()
    uploaded_file = st.file_uploader("Or upload a new PDF file:", type=["pdf"])

# Determine which file to process
file_path_to_process = None

if uploaded_file is not None:
    # Save new file to pending queue
    pending_path = os.path.join(pending_dir, uploaded_file.name)
    with open(pending_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success("File uploaded to queue! Check terminal running `worker.py`.")
elif selected_file and selected_file != "-- Select --":
    # Use existing completed file
    file_path_to_process = os.path.join(completed_dir, selected_file)

if file_path_to_process:
    # Reset session state if the file changes so we don't show old data
    if "current_file" not in st.session_state or st.session_state.current_file != file_path_to_process:
        st.session_state.current_file = file_path_to_process
        if "extracted_data" in st.session_state:
            del st.session_state.extracted_data
        if "messages" in st.session_state:
            del st.session_state.messages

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
                # Store the result in session_state so it survives screen refreshes
                st.session_state.extracted_data = extraction_chain.invoke({"text": full_text})
            except Exception as e:
                st.error(f"Failed to extract data. Error: {e}")
                
    if "extracted_data" in st.session_state:
        st.write("### Results")
        tab1, tab2 = st.tabs(["📊 Formatted Table", "💻 Raw JSON"])
        
        with tab1:
            if isinstance(st.session_state.extracted_data, dict):
                st.table([{"Key": k, "Value": v} for k, v in st.session_state.extracted_data.items()])
            else:
                st.write("Could not parse as a dictionary.")
        
        with tab2:
            st.json(st.session_state.extracted_data)

    st.divider()

    # ---------------------------------------------------------
    # FEATURE 2: RAG (Vector Database Q&A)
    # ---------------------------------------------------------
    st.subheader("💬 Ask questions about the document")
    
    # Process for RAG
    with st.spinner("Connecting to Vector Database..."):
        if "vector_db" not in st.session_state:
            # The background worker has already created the embeddings.
            # We just load the existing database.
            vectorstore = Chroma(
                persist_directory="./chroma_db",
                embedding_function=embeddings
            )
            st.session_state.vector_db = vectorstore
            
            # Fetch all documents to build the BM25 Index
            all_docs_dict = vectorstore.get()
            
            # Reconstruct Document objects
            docs = []
            if all_docs_dict['documents']:
                for t, m in zip(all_docs_dict['documents'], all_docs_dict['metadatas']):
                    docs.append(Document(page_content=t, metadata=m))
            
            chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            
            if docs:
                bm25_retriever = BM25Retriever.from_documents(docs)
                bm25_retriever.k = 3
                
                ensemble_retriever = EnsembleRetriever(
                    retrievers=[bm25_retriever, chroma_retriever],
                    weights=[0.5, 0.5]
                )
                st.session_state.retriever = ensemble_retriever
            else:
                st.session_state.retriever = chroma_retriever
            
            st.success("Vector Database connected!")

    # Chat interface using Streamlit session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask a specific question (e.g., 'What is the payment status?'):"):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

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
            
            response = retrieval_chain.invoke({"input": prompt})
            answer = response["answer"]
            
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(answer)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": answer})

    st.success(f"Working with file `{file_path_to_process}`. Database persisted at `./chroma_db/`")

else:
    st.info("Upload a PDF to get started.")

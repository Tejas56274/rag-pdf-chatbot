import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ---------------------------------------------------------------------------
# Configuration & Secrets
# ---------------------------------------------------------------------------
# Retrieve the GROQ API key safely. If it is missing, inform the user and stop
# the app early to avoid a runtime KeyError.
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in Streamlit secrets. Please add it to `.streamlit/secrets.toml`."
             )
    st.stop()

st.set_page_config(page_title="PDF Chat AI", layout="centered")
st.title("📄 PDF AI Chatbot")
st.write("Upload your PDF and ask questions!")

# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
@st.cache_resource
def get_embeddings():
    """Create and cache the HuggingFace embedding model.

    The model is downloaded only once per session, improving performance.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# PDF Processing
# ---------------------------------------------------------------------------
def process_pdf(uploaded_file):
    """Save the uploaded PDF to a temporary file, split it, and build a retriever.

    Parameters
    ----------
    uploaded_file: UploadedFile
        The PDF file uploaded via Streamlit's file_uploader.
    """
    temp_path = "temp_uploaded.pdf"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    docs = PyPDFLoader(temp_path).load()
    splits = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    vectorstore = Chroma.from_documents(documents=splits, embedding=get_embeddings())
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# ---------------------------------------------------------------------------
# Sidebar – File Upload
# ---------------------------------------------------------------------------
st.sidebar.header("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file:
    # Detect a new upload and reset relevant session state.
    previous_name = st.session_state.get("uploaded_file_name")
    if previous_name != uploaded_file.name:
        # New file – clear old retriever and chat history.
        for key in ["retriever", "chat_history"]:
            st.session_state.pop(key, None)
        st.session_state["uploaded_file_name"] = uploaded_file.name

    if "retriever" not in st.session_state:
        with st.spinner("Processing PDF..."):
            st.session_state.retriever = process_pdf(uploaded_file)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # -----------------------------------------------------------------------
    # Prompt & LLM setup
    # -----------------------------------------------------------------------
    prompt = ChatPromptTemplate.from_template(
        """
You are an AI assistant.
Answer ONLY using the provided context.
If the answer is not present in the context, reply:
'I couldn't find the answer in the uploaded PDF.'

Context:
{context}

Question:
{question}

Answer:
"""
    )

    llm = ChatGroq(api_key=GROQ_API_KEY, model="llama-3.3-70b-versatile", temperature=0)

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    rag_chain = (
        {"context": st.session_state.retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # -----------------------------------------------------------------------
    # Display chat history
    # -----------------------------------------------------------------------
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # -----------------------------------------------------------------------
    # User input
    # -----------------------------------------------------------------------
    user_query = st.chat_input("Ask a question...")
    if user_query:
        with st.chat_message("user"):
            st.write(user_query)
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("assistant"):
            try:
                answer = rag_chain.invoke(user_query)
                st.write(answer)
            except Exception as e:
                st.exception(e)
                answer = f"Error: {e}"
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("👈 Upload a PDF from the sidebar.")

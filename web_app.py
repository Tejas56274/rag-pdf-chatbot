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
# Streamlit configuration and title
# ---------------------------------------------------------------------------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

st.set_page_config(page_title="PDF Chat AI", layout="centered")
st.title("📄 PDF AI Chatbot")
st.write("Upload your PDF and ask questions!")

# ---------------------------------------------------------------------------
# Cached embeddings – loaded once per session for efficiency
# ---------------------------------------------------------------------------
@st.cache_resource
def get_embeddings():
    """Return a HuggingFace embedding model cached for the session.

    Using ``st.cache_resource`` ensures the model is downloaded only once and
    reused across multiple PDF uploads, reducing latency.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# PDF processing helper
# ---------------------------------------------------------------------------
def process_pdf(uploaded_file):
    """Load a PDF, split it into chunks and build a retriever.

    The temporary file is written to the working directory; this is safe in the
    isolated dev container used for the app. The function returns a retriever
    that can fetch the top *k* relevant chunks.
    """
    with open("temp_uploaded.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    docs = PyPDFLoader("temp_uploaded.pdf").load()
    splits = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    vectorstore = Chroma.from_documents(documents=splits, embedding=get_embeddings())
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# ---------------------------------------------------------------------------
# Sidebar – PDF upload
# ---------------------------------------------------------------------------
st.sidebar.header("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file:
    # Detect a new PDF upload (different filename) and rebuild the retriever.
    if (
        "uploaded_file_name" not in st.session_state
        or st.session_state.uploaded_file_name != uploaded_file.name
    ):
        with st.spinner("Processing PDF..."):
            st.session_state.retriever = process_pdf(uploaded_file)
            st.session_state.uploaded_file_name = uploaded_file.name
            # Reset chat history when the document changes.
            st.session_state.chat_history = []
    else:
        # Ensure the retriever exists for the first upload.
        if "retriever" not in st.session_state:
            with st.spinner("Processing PDF..."):
                st.session_state.retriever = process_pdf(uploaded_file)
                st.session_state.uploaded_file_name = uploaded_file.name
                st.session_state.chat_history = []

    # Initialise chat history if missing (covers the very first run).
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # -----------------------------------------------------------------------
    # Prompt template and LLM configuration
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
    # Render previous chat history
    # -----------------------------------------------------------------------
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.write(m["content"])

    # -----------------------------------------------------------------------
    # New user query handling
    # -----------------------------------------------------------------------
    q = st.chat_input("Ask a question...")
    if q:
        with st.chat_message("user"):
            st.write(q)
        st.session_state.chat_history.append({"role": "user", "content": q})
        with st.chat_message("assistant"):
            try:
                ans = rag_chain.invoke(q)
                st.write(ans)
            except Exception as e:
                st.exception(e)
                ans = f"Error: {e}"
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
else:
    st.info("👈 Upload a PDF from the sidebar.")

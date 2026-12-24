import os
import base64
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
load_dotenv()

st.title("Multimodal + RAG AI Chatbot")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY"),
)
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    api_key = os.getenv("GOOGLE_API_KEY"),
)

# 1. Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if  "raw_pdf_b64" not in st.session_state:
    st.session_state.raw_pdf_b64 = None
if "indexed_file" not in st.session_state:
    st.session_state.indexed_file = None

# 2. Sidebar uploaders (Image + PDF) & Clear button
uploaded_image = st.sidebar.file_uploader(
    "Upload an image", type=["png", "jpg", "jpeg", "webp"]
)
if uploaded_image:
    st.sidebar.image(uploaded_image, caption="Uploaded Image", use_container_width=True)

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for RAG", type=["pdf"])

# Index the PDF only once when uploaded or changed
if uploaded_pdf and st.session_state.indexed_file != uploaded_pdf.name:
    st.session_state.vectorstore = None
    st.session_state.raw_pdf_b64 = None
    with st.sidebar.status("Processing PDF..."):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_pdf.getvalue())
                tmp_path = tmp_file.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]

        if chunks:
            st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
            st.sidebar.success(f"Indexed {len(chunks)} chunks from {uploaded_pdf.name}")
        else:
            # Scanned / image-only PDF: let Gemini read it directly
            st.session_state.raw_pdf_b64 = base64.b64encode(
                uploaded_pdf.getvalue()
            ).decode("utf-8")
            st.sidebar.info(
                f"No embedded text found in {uploaded_pdf.name} (looks scanned). "
                "Sending the PDF directly to Gemini instead."
            )

        st.session_state.indexed_file = uploaded_pdf.name

if st.sidebar.button("Clear Chat & Knowledge Base"):
    st.session_state.messages = []
    st.session_state.vectorstore = None
    st.session_state.indexed_file = None
    st.session_state.raw_pdf_b64 = None
    st.rerun()

# 3. Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("image"):
            st.image(msg["image"], width=250)

# 4. Handle new user input
prompt = st.chat_input("Ask about the PDF, image, or chat...")

if prompt:
    with st.chat_message("user"):
        st.write(prompt)
        if uploaded_image:
            st.image(uploaded_image, width=250)

    user_entry = {"role": "user", "content": prompt}
    if uploaded_image:
        user_entry["image"] = uploaded_image.getvalue()
    st.session_state.messages.append(user_entry)

    # 5. Retrieve relevant PDF chunks if a vectorstore exists
    augmented_prompt = prompt
    if st.session_state.vectorstore is not None:
        retrieved_docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
        context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)
        augmented_prompt = (
            f"Use the following document context to help answer the question. "
            f"If the context is not relevant, answer normally.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {prompt}"
        )

    # 6. Build conversation history for LangChain
    langchain_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            langchain_history.append(HumanMessage(content=m["content"]))
        else:
            langchain_history.append(AIMessage(content=m["content"]))

    content_parts = [{"type": "text", "text": augmented_prompt}]

    if uploaded_image:
        b64_string = base64.b64encode(uploaded_image.getvalue()).decode("utf-8")
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{uploaded_image.type};base64,{b64_string}"},
            }
        )

    if st.session_state.raw_pdf_b64:
        content_parts.append(
            {
                "type": "file",
                "base64": st.session_state.raw_pdf_b64,
                "mime_type": "application/pdf",
            }
        )

    current_msg = HumanMessage(
        content=content_parts if len(content_parts) > 1 else augmented_prompt
    )
    langchain_history.append(current_msg)

    # 7. Stream response
    def stream_text():
        for chunk in llm.stream(langchain_history):
            if chunk.text:
                yield chunk.text


    with st.chat_message("assistant"):
        full_response = st.write_stream(stream_text)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
# Multimodal + RAG AI Chatbot

A Streamlit chatbot powered by Google Gemini that can chat, look at images and answer questions about your PDFs using Retrieval-Augmented Generation (RAG).

## Features

- **Conversational chat** with history kept for the session
- **Image understanding**: upload a PNG, JPG, JPEG or WEBP and ask about it
- **PDF Q&A with RAG**: text is chunked, embedded and searched with FAISS
- **Scanned PDF fallback**: PDFs with no extractable text are sent directly to Gemini
- **Streaming responses**
- **One-click reset** of the chat and knowledge base

## Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| LLM | `gemini-3.5-flash-lite` |
| Embeddings | `gemini-embedding-2` |
| Framework | LangChain |
| Vector store | FAISS (in memory) |
| PDF loader | PyPDFLoader |

## How It Works

```mermaid
flowchart TD
    A[Upload PDF] --> B{Extractable text?}
    B -- Yes --> C[Split into chunks] --> D[Embed and store in FAISS]
    B -- No --> E[Keep PDF as base64]
    Q[User question] --> F[Retrieve top 3 chunks, if indexed]
    D --> F
    F --> G[Gemini]
    Q --> G
    E --> G
    I[Uploaded image] --> G
    G --> H[Streamed answer]
```

Text is split into chunks of 1000 characters with an overlap of 150.

## Getting Started

### Prerequisites

- Python 3.10 or later
- A Google API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install streamlit python-dotenv langchain-google-genai langchain-core langchain-community langchain-text-splitters faiss-cpu pypdf
```

### Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

Add `.env` to your `.gitignore` so the key is never committed.

### Run

```bash
streamlit run app.py
```

## Usage

1. Type a message to chat.
2. Upload an image from the sidebar and ask about it.
3. Upload a PDF, wait for processing to finish, then ask questions about it.
4. Click **Clear Chat & Knowledge Base** to reset the chat and PDF index. To remove uploaded files, use the **×** next to each one.

## Limitations

- One image and one PDF at a time
- Chat history and the FAISS index are lost when the session ends
- Earlier turns are replayed as text only, without their images
- An uploaded image is sent with every message until you remove it
- Removing a PDF from the uploader does not remove its index
- A different PDF with the same filename is not re-indexed

## Future Improvements

- Support multiple PDFs
- Save the vector index to disk
- Show source page numbers with answers
- Detect file changes by content hash instead of filename

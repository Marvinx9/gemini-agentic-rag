import os
import tempfile
from datetime import datetime
from typing import List
from pathlib import Path

import streamlit as st
import bs4
from dotenv import load_dotenv
from google import genai

from agno.agent import Agent
from agno.models.google import Gemini

from langchain_community.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
)
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from sqlalchemy import create_engine

load_dotenv()

class Settings:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    POSTGRES_URL = os.getenv("POSTGRES_URL")

missing_vars = [
    name for name, value in vars(Settings).items()
    if name.isupper() and not value
]

if missing_vars:
    raise RuntimeError(f"Missing environment variables: {missing_vars}")

COLLECTION_NAME = "gemini_rag_documents"
EMBEDDING_MODEL = "models/text-embedding-004"

class GeminiEmbedder(Embeddings):
    def __init__(self):
        self.client = genai.Client(api_key=Settings.GOOGLE_API_KEY)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )
        return response.embeddings[0].values

st.set_page_config(
    page_title="Agentic RAG Gemini (PostgreSQL)",
    layout="wide"
)
st.title("Agentic RAG with Gemini + PostgreSQL (pgvector)")

for key, default in {
    "vector_store": None,
    "processed_documents": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.sidebar.header("Data Ingestion")

if st.sidebar.button("Clear Chat"):
    st.rerun()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

def process_pdf(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.getvalue())
        docs = PyPDFLoader(tmp.name).load()

    for d in docs:
        d.metadata.update({
            "source_type": "pdf",
            "file_name": file.name,
            "timestamp": datetime.now().isoformat(),
        })

    return splitter.split_documents(docs)

def process_web(url: str):
    loader = WebBaseLoader(
        web_paths=(url,),
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                class_=("content", "main", "post-content")
            )
        ),
    )

    docs = loader.load()

    for d in docs:
        d.metadata.update({
            "source_type": "url",
            "url": url,
            "timestamp": datetime.now().isoformat(),
        })

    return splitter.split_documents(docs)

def process_md(file_or_path):
    if hasattr(file_or_path, "read"):
        content = file_or_path.read().decode("utf-8")
        name = file_or_path.name
    else:
        content = Path(file_or_path).read_text(encoding="utf-8")
        name = Path(file_or_path).name

    doc = Document(
        page_content=content,
        metadata={
            "source_type": "markdown",
            "file_name": name,
            "timestamp": datetime.now().isoformat(),
        }
    )

    return splitter.split_documents([doc])

engine = create_engine(Settings.POSTGRES_URL)

def create_vector_store(documents):
    store = PGVector(
        embeddings=GeminiEmbedder(),
        collection_name=COLLECTION_NAME,
        connection=engine,
        use_jsonb=True,
    )
    store.add_documents(documents)
    return store

def query_rewriter_agent():
    return Agent(
        name="Query Rewriter",
        model=Gemini(id="gemini-2.0-flash"),
        instructions="Rewrite the user question to be precise and retrieval-friendly."
    )

def rag_agent():
    return Agent(
        name="RAG Agent",
        model=Gemini(id="gemini-2.0-flash"),
        instructions=(
            "Answer ONLY using the provided context."
            "If the context is insufficient, clearly indicate that the information was not found, and answer in Brazilian Portuguese."
        )
    )

pdf = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
md = st.sidebar.file_uploader("Upload Markdown", type=["md"])
url = st.sidebar.text_input("Or enter URL")

if pdf and pdf.name not in st.session_state.processed_documents:
    docs = process_pdf(pdf)
    if not st.session_state.vector_store:
        st.session_state.vector_store = create_vector_store(docs)
    else:
        st.session_state.vector_store.add_documents(docs)

    st.session_state.processed_documents.append(pdf.name)
    st.sidebar.success(f"PDF added: {pdf.name}")

if md and md.name not in st.session_state.processed_documents:
    docs = process_md(md)
    if not st.session_state.vector_store:
        st.session_state.vector_store = create_vector_store(docs)
    else:
        st.session_state.vector_store.add_documents(docs)

    st.session_state.processed_documents.append(md.name)
    st.sidebar.success(f"Markdown added: {md.name}")

if url and url not in st.session_state.processed_documents:
    docs = process_web(url)
    if not st.session_state.vector_store:
        st.session_state.vector_store = create_vector_store(docs)
    else:
        st.session_state.vector_store.add_documents(docs)

    st.session_state.processed_documents.append(url)
    st.sidebar.success("URL added")

prompt = st.chat_input("Ask about your documents...")

if prompt:
    with st.chat_message("user"):
        st.write(prompt)

    rewritten = query_rewriter_agent().run(prompt).content

    context = ""
    docs = []

    if st.session_state.vector_store:
        retriever = st.session_state.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        docs = retriever.invoke(rewritten)
        with st.expander("🔍 Debug - Documentos Recuperados"):
            for i, d in enumerate(docs, 1):
                print(d.metadata)

        context = "\n\n".join(d.page_content for d in docs)

    response = rag_agent().run(
        f"Context:\n{context}\n\nQuestion:\n{prompt}"
    )

    with st.chat_message("assistant"):
        st.write(response.content)

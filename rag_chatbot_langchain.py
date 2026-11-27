"""
AI Document Chatbot - RAG (Production Version)
==============================================
A complete Retrieval-Augmented Generation chatbot built with
LangChain + LangGraph, OpenAI embeddings and a FAISS vector store.

What it does
------------
1. Loads your documents (PDF and TXT) from a folder.
2. Splits them into overlapping chunks.
3. Embeds the chunks and stores them in a FAISS vector database.
4. For every question, retrieves the most relevant chunks and asks a
   GPT chat model to answer using ONLY those chunks.
5. Every answer ends with source citations (file name + page), and if
   the answer is not in the documents the bot honestly says so -
   it never invents information.

The conversation flow is a small LangGraph state machine:

    question -> [retrieve] -> [generate] -> answer with sources

Setup
-----
    pip install -r requirements.txt
    export OPENAI_API_KEY="sk-..."        # your own OpenAI key
    python rag_chatbot_langchain.py --docs ./my_documents

Put your PDF/TXT files in the docs folder, run the script, and chat.
Type "exit" to quit. The FAISS index is cached in ./faiss_index so
later runs start instantly (delete that folder after changing docs).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TypedDict

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 200        # overlap keeps context across chunk borders
TOP_K = 4                  # chunks retrieved per question
INDEX_DIR = Path("faiss_index")

SYSTEM_PROMPT = """You are a helpful customer-support assistant.
Answer the user's question using ONLY the context below, which was
retrieved from the company's own documents.

Rules:
- If the answer is not in the context, say exactly:
  "I don't have that information in my documents."
- Never invent prices, dates, policies or contact details.
- Keep answers short, clear and friendly.
- After the answer, list the sources you used like: [Source: file.pdf, page 3]

Context:
{context}
"""


# --------------------------------------------------------------------------
# Step 1-3: Load, chunk, embed and store the documents
# --------------------------------------------------------------------------
def load_documents(docs_dir: Path) -> list[Document]:
    """Load all PDF and TXT files from a folder."""
    pdf_loader = DirectoryLoader(
        str(docs_dir), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    txt_loader = DirectoryLoader(
        str(docs_dir), glob="**/*.txt",
        loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    documents = pdf_loader.load() + txt_loader.load()
    if not documents:
        raise FileNotFoundError(f"No PDF or TXT documents found in {docs_dir}")
    return documents


def build_or_load_index(docs_dir: Path) -> FAISS:
    """Create the FAISS index from the documents, or reuse the cached one."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    if INDEX_DIR.exists():
        print(f"Loading cached vector index from {INDEX_DIR} ...")
        return FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )

    print(f"Loading documents from {docs_dir} ...")
    documents = load_documents(docs_dir)
    print(f"Loaded {len(documents)} pages/files. Splitting into chunks ...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks. Building FAISS index ...")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Index saved to {INDEX_DIR}.")
    return vectorstore


# --------------------------------------------------------------------------
# Step 4-5: The LangGraph RAG pipeline (retrieve -> generate)
# --------------------------------------------------------------------------
class RagState(TypedDict):
    question: str
    context_docs: list[Document]
    answer: str


def make_retrieve_node(vectorstore: FAISS):
    """Graph node: find the chunks most relevant to the question."""

    def retrieve(state: RagState) -> RagState:
        docs = vectorstore.similarity_search(state["question"], k=TOP_K)
        return {"context_docs": docs}

    return retrieve


def make_generate_node(llm: ChatOpenAI):
    """Graph node: answer from the retrieved chunks only, with citations."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm

    def generate(state: RagState) -> RagState:
        docs = state["context_docs"]
        if not docs:
            return {"answer": "I don't have that information in my documents."}

        context = "\n\n---\n\n".join(d.page_content for d in docs)
        response = chain.invoke(
            {"context": context, "question": state["question"]}
        )
        answer = response.content

        # Guarantee citations even if the model forgets them.
        if "[Source:" not in answer:
            sources = []
            for d in docs:
                name = Path(d.metadata.get("source", "document")).name
                page = d.metadata.get("page")
                label = f"{name}, page {page + 1}" if page is not None else name
                if label not in sources:
                    sources.append(label)
            answer += "\n\nSources: " + "; ".join(f"[{s}]" for s in sources)
        return {"answer": answer}

    return generate


def build_graph(vectorstore: FAISS, llm: ChatOpenAI):
    """Wire the two nodes into a LangGraph state machine."""
    graph = StateGraph(RagState)
    graph.add_node("retrieve", make_retrieve_node(vectorstore))
    graph.add_node("generate", make_generate_node(llm))
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


# --------------------------------------------------------------------------
# CLI chat loop
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="AI Document Chatbot (RAG)")
    parser.add_argument(
        "--docs", default="documents",
        help="Folder containing your PDF/TXT documents (default: ./documents)",
    )
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit(
            "ERROR: OPENAI_API_KEY is not set.\n"
            "Get a key at https://platform.openai.com/api-keys and run:\n"
            '  export OPENAI_API_KEY="sk-..."'
        )

    docs_dir = Path(args.docs)
    if not docs_dir.exists():
        sys.exit(f"ERROR: documents folder not found: {docs_dir.resolve()}")

    vectorstore = build_or_load_index(docs_dir)
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    app = build_graph(vectorstore, llm)

    print("\n" + "=" * 60)
    print("AI Document Chatbot is ready. Ask a question about your")
    print("documents, or type 'exit' to quit.")
    print("=" * 60)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        result = app.invoke({"question": question})
        print(f"\nChatbot: {result['answer']}")


if __name__ == "__main__":
    main()

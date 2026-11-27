"""
AI Document Chatbot - RAG Demo (no API key needed)
===================================================
A small, fully runnable demo of Retrieval-Augmented Generation (RAG).

How it works:
  1. Load a knowledge base (sample_docs.txt - a fictional company's FAQ).
  2. Turn every paragraph into a TF-IDF vector (scikit-learn).
  3. For each question, find the paragraph whose vector is closest
     (cosine similarity) - this is the "retrieval" step.
  4. Answer using ONLY that paragraph - this is the "grounded answer" step.

The production version (rag_chatbot_langchain.py) does the same thing with
real embeddings, a FAISS vector store and a GPT model.

Run:  python rag_demo.py
"""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_FILE = Path(__file__).with_name("sample_docs.txt")

# Questions a customer might ask the chatbot.
SAMPLE_QUESTIONS = [
    "How long does standard delivery take and what does it cost?",
    "Can I return a product if I change my mind?",
    "What does the product warranty cover?",
    "How can I reset my account password?",
    "How do I track my order?",
]

# If the best match is weaker than this, the bot honestly says it does not know
# instead of making something up - exactly like the production version.
MIN_SCORE = 0.05


def load_documents(path: Path) -> list[str]:
    """Split the knowledge base into paragraphs (one document each)."""
    text = path.read_text(encoding="utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


class RagDemo:
    """Minimal RAG engine: TF-IDF retrieval + grounded answers."""

    def __init__(self, documents: list[str]):
        self.documents = documents
        # Word uni+bi-grams ("standard delivery" as one feature) with
        # sublinear TF scaling - noticeably better matching on short FAQs.
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.doc_vectors = self.vectorizer.fit_transform(documents)

    def retrieve(self, question: str):
        """Return (best_document, score) for a question."""
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.doc_vectors)[0]
        best_idx = int(scores.argmax())
        return self.documents[best_idx], float(scores[best_idx])

    def answer(self, question: str) -> str:
        doc, score = self.retrieve(question)
        if score < MIN_SCORE:
            return ("I don't have that information in my documents. "
                    "Please contact support and we will be happy to help.")
        return doc


def main() -> None:
    documents = load_documents(DOCS_FILE)
    bot = RagDemo(documents)

    print("=" * 72)
    print("AI DOCUMENT CHATBOT - RAG DEMO")
    print("Knowledge base: TechNova Store FAQ (fictional sample company)")
    print(f"Documents loaded: {len(documents)} paragraphs")
    print("Retrieval: TF-IDF + cosine similarity (scikit-learn)")
    print("=" * 72)

    for i, question in enumerate(SAMPLE_QUESTIONS, start=1):
        doc, score = bot.retrieve(question)
        print(f"\n--- Question {i} ---")
        print(f"Customer: {question}")
        print(f"Matched document score: {score:.2f}")
        print(f"Chatbot: {bot.answer(question)}")

    print("\n" + "=" * 72)
    print("Demo finished. Every answer above was copied from the single")
    print("best-matching document - the chatbot invents nothing.")
    print("=" * 72)


if __name__ == "__main__":
    main()

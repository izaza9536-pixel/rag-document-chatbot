# AI Document Chatbot — RAG (Retrieval-Augmented Generation)

**A sample / demo portfolio project by Izaz Ahmad — AI Chatbot & Agent Developer.**
The knowledge base is a **fictional company** ("TechNova Store") invented for this
demo, so anyone can run it and see exactly how the system works.

---

## What is RAG, in simple words?

A normal chatbot answers from what the AI model memorised during training —
so it can confidently invent wrong prices, wrong policies and wrong dates.

A **RAG chatbot** works like an open-book exam instead:

1. **Documents** — you give it your real documents (PDFs, FAQs, manuals, web pages).
2. **Chunks** — the documents are cut into small pieces.
3. **Vector Store** — each piece is converted into numbers (embeddings) and stored
   in a searchable database (FAISS).
4. **Question** — when a customer asks something, the system first *searches* for
   the pieces that match the question.
5. **Answer** — the AI writes its answer using **only those pieces**, and shows
   the source. If the answer is not in the documents, it honestly says
   *"I don't have that information"* instead of making something up.

That is why businesses use RAG for support bots: answers stay true to *their*
documents, and the documents can be updated any time without retraining the AI.

---

## The two versions in this folder

| File | What it is | Needs an API key? |
|---|---|---|
| `rag_demo.py` | A small, complete RAG engine in pure Python: TF-IDF retrieval (scikit-learn) + cosine similarity over `sample_docs.txt`. Answers are copied from the single best-matching document. | **No — runs free, offline** |
| `rag_chatbot_langchain.py` | The production version: LangChain document loaders (PDF/TXT), chunking, OpenAI embeddings, FAISS vector store, a LangGraph pipeline (retrieve → generate) and a GPT chat model that answers only from the documents **with source citations**. Simple command-line chat loop. | Yes — your own OpenAI key |

Supporting files: `sample_docs.txt` (the fictional knowledge base, 12 FAQ
paragraphs), `demo_output.txt` (the real transcript of the demo run),
`requirements.txt`, `portfolio_image.png` (project summary image).

---

## Real demo results

Running `rag_demo.py` loads the 12-paragraph TechNova FAQ and answers 5 sample
questions. Every question matched the **correct** document (full transcript in
`demo_output.txt`):

| # | Question | Matched document | Score |
|---|---|---|---|
| 1 | How long does standard delivery take and what does it cost? | Shipping & delivery policy | 0.14 |
| 2 | Can I return a product if I change my mind? | Returns & refunds policy | 0.18 |
| 3 | What does the product warranty cover? | Warranty policy | 0.31 |
| 4 | How can I reset my account password? | Account password help | 0.37 |
| 5 | How do I track my order? | Order tracking help | 0.24 |

Questions that are **not** in the documents (for example *"What is the weather
in Paris today?"*) score below the safety threshold, and the chatbot replies
honestly that it does not have that information — the same behaviour the
production version is built around.

---

## How to run

### Demo version (free, no key)

```bash
pip install scikit-learn
python rag_demo.py
```

It prints the full question-and-answer transcript (also saved in
`demo_output.txt`).

### Production version (LangChain + LangGraph + GPT)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."        # your own OpenAI API key
mkdir documents                        # put your PDF/TXT files in here
python rag_chatbot_langchain.py --docs ./documents
```

The first run builds and caches a FAISS index (`./faiss_index`), then you can
chat in the terminal. Type `exit` to quit. Every answer includes its sources,
for example `[Source: handbook.pdf, page 3]`.

---

## What a client gets in the paid version

- A chatbot trained on **their** documents, website and FAQs
- Answers grounded in their data only — no invented prices or policies
- Source citations with every answer
- Full source code, a simple setup guide, and support until it runs

*This is a demonstration project built to show the technology. TechNova Store
is fictional and no real client data is included.*

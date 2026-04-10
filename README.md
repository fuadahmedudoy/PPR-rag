<p align="center">
  <h1 align="center">📜 Bangla RAG — PPR 2025 Question Answering</h1>
  <p align="center">
    A Retrieval-Augmented Generation system for answering questions about the <strong>Bangladesh Public Procurement Rules 2025</strong> in both Bangla and English.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LangChain-Framework-1C3C3C?logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Gemini-2.5_Flash-4285F4?logo=google&logoColor=white" alt="Gemini">
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-0467DF" alt="FAISS">
  <img src="https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
</p>

---

##  Overview

This project implements a **hybrid Retrieval-Augmented Generation (RAG)** pipeline designed to answer questions about the **সরকারি ক্রয় বিধিমালা ২০২৫ (Public Procurement Rules 2025)** of Bangladesh. The system processes a 271-page OCR-extracted Bangla document and enables accurate, page-referenced Q&A in both **Bangla** and **English**.

### Key Highlights

- **Hybrid Retrieval** — Combines BM25 (lexical) and FAISS (semantic) search with a 40/60 weighting for optimal recall
- **Bilingual Q&A** — Automatically responds in the language of the question (Bangla or English)
- **Page-Referenced Answers** — Every response cites the exact source page numbers from the document
- **Cross-Page Awareness** — Handles information that spans page boundaries using overlapping boundary chunks
- **Bangla-Optimized NLP** — Uses specialized text normalization for Bangla PDF extraction artifacts (broken vowel marks, nukta spacing, hasanta issues)

---

##  Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Question                        │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Ensemble Retriever   │
              │   (BM25 40% + FAISS    │
              │    Vector 60%)         │
              └─────────┬──────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
   ┌────────────┐ ┌──────────┐ ┌──────────────┐
   │  BM25      │ │  FAISS   │ │  Neighbor    │
   │  Retriever │ │  Vector  │ │  Page        │
   │  (Lexical) │ │  Search  │ │  Expansion   │
   └────────────┘ └──────────┘ └──────────────┘
                        │
                        ▼
              ┌────────────────────────┐
              │   Context Formatting   │
              │   (Page-tagged chunks) │
              └─────────┬──────────────┘
                        │
                        ▼
              ┌────────────────────────┐
              │   Gemini 2.5 Flash     │
              │   (LLM Generation)     │
              └─────────┬──────────────┘
                        │
                        ▼
              ┌────────────────────────┐
              │  Structured Answer     │
              │  + Page Citations      │
              │  + Explanation          │
              └────────────────────────┘
```

---

##  Components

| Component | Technology | Purpose |
|---|---|---|
| **Embedding Model** | [`l3cube-pune/bengali-sentence-similarity-sbert`](https://huggingface.co/l3cube-pune/bengali-sentence-similarity-sbert) | Bengali sentence embeddings (~950 MB) |
| **Vector Store** | FAISS (with persistence) | Semantic similarity search over document chunks |
| **Lexical Search** | BM25 (rank_bm25) | Keyword-based retrieval for exact term matching |
| **Retrieval Strategy** | LangChain EnsembleRetriever | Hybrid fusion of BM25 + Vector results |
| **LLM** | Google Gemini 2.5 Flash | Answer generation with low temperature (0.08) |
| **Framework** | LangChain | Orchestration of the RAG pipeline |
| **Text Splitter** | RecursiveCharacterTextSplitter | Bangla-aware chunking (3000 chars, 800 overlap) |

---

##  Project Structure

```
Rag PPR/
├── rag.ipynb          # Main notebook — full RAG pipeline
├── final_ppr.txt      # Pre-extracted OCR text from PPR 2025 (271 pages)
├── ppr2025.pdf        # Original PDF of the PPR 2025 document
└── README.md          # This file
```

---

## ⚙️ Setup & Installation

### Prerequisites

- **Kaggle Notebook** with GPU enabled (NVIDIA Tesla T4 recommended)
- **Google API Key** for Gemini (stored in Kaggle Secrets as `GOOGLE_API_KEY`)
- Internet access enabled on the Kaggle notebook

### Step 1 — Install Dependencies

```bash
pip install -q flask flask-cors python-dotenv langchain langchain-text-splitters \
    langchain-huggingface langchain-google-genai langchain-community langchain-classic \
    langchain-core faiss-cpu sentence-transformers rank_bm25
```

### Step 2 — Configure API Key

Set your Google API Key using Kaggle Secrets:

```python
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["GOOGLE_API_KEY"] = secrets.get_secret("GOOGLE_API_KEY")
```

### Step 3 — Run the Notebook

Execute all cells in `rag.ipynb` sequentially. The pipeline will:

1. Download and cache the Bengali SBERT embedding model
2. Load and normalize the Bangla text from `final_ppr.txt`
3. Split the document into 548 chunks (including cross-page boundary chunks)
4. Build the FAISS vector index (persisted to disk for reuse)
5. Initialize the hybrid BM25 + Vector retriever
6. Create the RAG chain with Gemini 2.5 Flash

---

##  Usage

### Asking a Question

Modify the `question` variable in the test cells and run:

```python
question = "অভিযোগ ও আপিল এ অভিযোগ করিবার অধিকার নিয়ে কি বলা আছে?"

if rag_chain is not None:
    answer = rag_chain.invoke(question)
    print(f"Answer:\n{answer}")
```

### Example Queries

| Language | Question | Topic |
|---|---|---|
| বাংলা | `দরপত্র জামানতের মেয়াদ বৃদ্ধি নিয়ে কি বলা আছে?` | Tender security validity extension |
| বাংলা | `e-GP কি?` | Electronic Government Procurement |
| বাংলা | `১৪৩ নম্বর বিধি কি?` | Rule 143 — Quality & Cost Based Selection |
| English | `What are the steps for Opening Tenders?` | Tender opening procedures |
| English | `What is e-GP?` | e-Government Procurement definition |

### Response Format

Each answer includes:

- **বিস্তারিত উত্তর / Detailed Answer** — Direct information from the document with page citations
- **ব্যাখ্যা / Explanation** — Simplified explanation of key concepts and legal terms

---

## 🔧 Technical Details

### Text Processing Pipeline

1. **OCR Text Loading** — Reads pre-extracted text from `final_ppr.txt`
2. **Bangla Normalization** — Fixes common PDF extraction artifacts:
   - Broken vowel diacritics (া, ি, ী, ু, ূ)
   - Nukta spacing issues
   - Hasanta (্) spacing problems
   - Gazette header removal
3. **Page-Aware Splitting** — Splits text by `--- PAGE X (ocr) ---` markers
4. **Cross-Page Boundary Chunks** — Creates 750-character overlapping chunks at page boundaries
5. **Recursive Chunking** — 3000-character chunks with 800-character overlap using Bangla-aware separators (`।`, `\n\n`, `\n`)

### Retrieval Strategy

- **BM25 Retriever**: Top 10 results, weight = 0.4
- **FAISS Vector Retriever**: Top 10 results, weight = 0.6
- **Neighbor Page Expansion**: Automatically includes adjacent pages (±1) from retrieved results
- **Logging Retriever**: Separate retriever (top 20) for debugging retrieved chunks

### LLM Configuration

| Parameter | Value |
|---|---|
| Model | `gemini-2.5-flash` |
| Temperature | `0.08` |
| Max Tokens | `16384` |

---

##  Document Statistics

| Metric | Value |
|---|---|
| Total Pages | 271 |
| Total Characters | ~524,763 |
| Total Chunks | 548 (including cross-page) |
| Cross-Page Chunks | 270 |
| Source Document | PPR 2025 (সরকারি ক্রয় বিধিমালা ২০২৫) |

---

##  License

This project is intended for educational and research purposes. The PPR 2025 document is a public government document of Bangladesh.

---

##  Acknowledgements

- [L3Cube Pune](https://huggingface.co/l3cube-pune) for the Bengali Sentence Similarity SBERT model
- [LangChain](https://github.com/langchain-ai/langchain) for the RAG framework
- [Google](https://ai.google.dev/) for the Gemini API
- [Meta AI / Facebook Research](https://github.com/facebookresearch/faiss) for FAISS
- [Kaggle](https://www.kaggle.com/) for the GPU-enabled notebook environment

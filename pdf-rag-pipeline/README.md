# PDF RAG Pipeline — Cosine Similarity

An end-to-end Retrieval-Augmented Generation (RAG) project that accepts a PDF as its knowledge base, extracts and chunks the text, creates embeddings, retrieves the most relevant chunks using cosine similarity, and optionally generates a grounded answer using Ollama.

## Project structure

```text
pdf-rag-pipeline/
├── data/
│   └── .gitkeep
├── notebooks/
│   └── pdf_rag_pipeline.ipynb
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Setup

Python 3.10+ is recommended.

```bash
git clone <your-github-repository-url>
cd pdf-rag-pipeline

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the embedding model `sentence-transformers/all-MiniLM-L6-v2`.

## 2. Run the Python application

Put your PDF anywhere on your computer and pass its path:

```bash
python main.py --pdf "data/your_document.pdf"
```

Ask one question and exit:

```bash
python main.py --pdf "data/your_document.pdf" --question "What is this document about?"
```

Retrieve chunks without an LLM:

```bash
python main.py --pdf "data/your_document.pdf" --no-llm
```

Change the number of retrieved chunks:

```bash
python main.py --pdf "data/your_document.pdf" --top-k 5
```

## 3. Optional: use Ollama for answer generation

The retrieval pipeline works without Ollama. To generate natural-language answers locally:

1. Install Ollama from https://ollama.com/
2. Download a model:

```bash
ollama pull llama3.2
```

3. Ensure Ollama is running, then run `main.py` normally.

You can select another locally available model:

```bash
python main.py --pdf "data/your_document.pdf" --ollama-model llama3.2
```

## 4. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open `notebooks/pdf_rag_pipeline.ipynb`, run the cells from top to bottom, and set `PDF_PATH` to your PDF location.

## How cosine similarity works

For query vector **A** and document-chunk vector **B**:

```text
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

A higher score means the vectors point in a more similar direction. The pipeline ranks all chunk embeddings against the question embedding and returns the top-k chunks.

Embeddings are normalized when generated, and scikit-learn's `cosine_similarity` is used explicitly for retrieval.

## Pipeline limitations

- Text-based PDFs are supported. Scanned/image-only PDFs need OCR before extraction.
- The initial implementation builds the knowledge base in memory each run; it does not yet persist embeddings to a vector database.
- Similarity scores are ranking signals, not guaranteed probabilities or measures of factual correctness.
- The LLM is instructed to answer only from retrieved context, but generated answers should still be checked against the cited pages.

## Push to GitHub

```bash
git init
git add .
git commit -m "Build end-to-end PDF RAG pipeline with cosine similarity"
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
```

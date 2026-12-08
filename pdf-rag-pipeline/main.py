"""
End-to-end PDF RAG pipeline.
- Extracts PDF text page by page
- Splits text into overlapping chunks
- Embeds chunks with Sentence Transformers
- Retrieves relevant chunks using cosine similarity
- Optionally generates an answer with a local Ollama model
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentChunk:
    text: str
    page: int
    chunk_id: int


class PDFRAG:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.embedder = SentenceTransformer(embedding_model)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks: List[DocumentChunk] = []
        self.embeddings: np.ndarray | None = None

    def load_pdf(self, pdf_path: str | Path) -> List[DocumentChunk]:
        path = Path(pdf_path)
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise FileNotFoundError(f"Please provide an existing PDF file: {path}")

        reader = PdfReader(str(path))
        extracted = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                extracted.append((page_number, text))

        if not extracted:
            raise ValueError("No extractable text found. The PDF may be scanned; run OCR first.")

        chunks: List[DocumentChunk] = []
        chunk_id = 0
        for page_number, page_text in extracted:
            for chunk_text in self.splitter.split_text(page_text):
                if chunk_text.strip():
                    chunks.append(DocumentChunk(chunk_text, page_number, chunk_id))
                    chunk_id += 1

        self.chunks = chunks
        return chunks

    def create_embeddings(self) -> np.ndarray:
        if not self.chunks:
            raise ValueError("Load a PDF before creating embeddings.")
        texts = [chunk.text for chunk in self.chunks]
        self.embeddings = self.embedder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=True
        )
        return self.embeddings

    def retrieve(self, question: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if self.embeddings is None:
            raise ValueError("Create embeddings before retrieval.")
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        query_embedding = self.embedder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        )
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        best_indices = np.argsort(scores)[::-1][:max(1, min(top_k, len(scores)))]

        results = []
        for index in best_indices:
            chunk = self.chunks[int(index)]
            results.append({
                "chunk_id": chunk.chunk_id,
                "page": chunk.page,
                "score": float(scores[index]),
                "text": chunk.text,
            })
        return results

    @staticmethod
    def generate_with_ollama(
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> str:
        context = "\n\n".join(
            f"[Page {item['page']} | Similarity {item['score']:.3f}]\n{item['text']}"
            for item in retrieved_chunks
        )
        prompt = f"""You are a helpful assistant. Answer the question using only the context below.
If the answer is not present in the context, say that the PDF does not provide enough information.
Do not invent facts. Mention relevant page numbers.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
        response = requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a PDF using RAG.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--question", help="Question to ask (omit for interactive mode)")
    parser.add_argument("--ollama-model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--no-llm", action="store_true", help="Only show retrieved chunks")
    args = parser.parse_args()

    rag = PDFRAG()
    chunks = rag.load_pdf(args.pdf)
    print(f"\nExtracted and split PDF into {len(chunks)} chunks.")
    rag.create_embeddings()
    print("Embeddings created successfully.")

    def ask(question: str):
        results = rag.retrieve(question, top_k=args.top_k)
        print("\n--- Retrieved chunks (ranked by cosine similarity) ---")
        for result in results:
            print(f"\nChunk {result['chunk_id']} | Page {result['page']} | Score: {result['score']:.4f}")
            print(result["text"])
        if not args.no_llm:
            try:
                answer = rag.generate_with_ollama(question, results, model=args.ollama_model)
                print("\n--- Generated answer ---\n" + answer)
            except requests.RequestException as exc:
                print(f"\nOllama request failed: {exc}")
                print("Check that Ollama is running and the model is downloaded.")

    if args.question:
        ask(args.question)
    else:
        print("\nEnter a question (type 'exit' to stop).")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                ask(question)


if __name__ == "__main__":
    main()

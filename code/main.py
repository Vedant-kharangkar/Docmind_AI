# ============================================================
#  DocMind AI — Complete Backend (main.py)
#  Place this file in: D:\RAG retrival pipeline\code\main.py
# ============================================================

import os
import uuid
import shutil
import requests
from typing import List

from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

import numpy as np
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb


# ============================================================
#  CONFIG — only change things here
# ============================================================



# ============================================================
#  GROQ API CALL
# ============================================================

def ask_gemini(prompt: str) -> str:
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type":  "application/json",
        }
        payload = {
            "model":      GROQ_MODEL,
            "messages":   [{"role": "user", "content": prompt}],
            "max_tokens": 1024
        }
        response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=60)
        result = response.json()
        if response.status_code != 200:
            return f"Groq API error: {result.get('error', {}).get('message', 'Unknown error')}"
        return result["choices"][0]["message"]["content"]
    except requests.exceptions.Timeout:
        return "Request timed out. Please try again."
    except Exception as e:
        return f"Error calling Groq: {str(e)}"


# ============================================================
#  EMBEDDING MANAGER
# ============================================================

class EmbeddingManager:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            self.model = SentenceTransformer(self.model_name)
            print(f"✅ Embedding model '{self.model_name}' loaded.")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not loaded.")
        return self.model.encode(texts, show_progress_bar=True)


# ============================================================
#  VECTOR STORE
# ============================================================

class VectorStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, persist_directory: str = VECTOR_STORE_DIR):
        self.collection_name   = collection_name
        self.persist_directory = persist_directory
        self.client            = None
        self.collection        = None
        self._initialize_store()

    def _initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Collection of PDF document chunks", "hnsw:space": "cosine"}
        )
        print(f"✅ Vector store ready — {self.collection.count()} chunks indexed.")

    def add_documents(self, documents, embeddings: np.ndarray):
        ids, metadatas, texts, emb_list = [], [], [], []
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            doc_id   = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            metadata = dict(doc.metadata)
            metadata["doc_index"]      = i
            metadata["content_length"] = len(doc.page_content)
            ids.append(doc_id)
            metadatas.append(metadata)
            texts.append(doc.page_content)
            emb_list.append(emb.tolist())

        batch = 5000
        for i in range(0, len(documents), batch):
            self.collection.add(
                ids=ids[i:i+batch],
                documents=texts[i:i+batch],
                metadatas=metadatas[i:i+batch],
                embeddings=emb_list[i:i+batch]
            )
        print(f"✅ Added {len(documents)} chunks to vector store.")


# ============================================================
#  RAG RETRIEVER
# ============================================================

class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store      = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 20, score_threshold: float = 0.0):
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            for i, (doc_id, doc, meta, distance) in enumerate(zip(
                results["ids"][0], results["documents"][0],
                results["metadatas"][0], results["distances"][0]
            )):
                similarity_score = 1 - distance
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "id": doc_id, "content": doc,
                        "metadata": meta, "similarity_score": similarity_score, "rank": i + 1
                    })
        return retrieved_docs


# ============================================================
#  RAG GENERATOR
# ============================================================

class RAGGenerator:
    def __init__(self, retriever: RAGRetriever):
        self.retriever = retriever

    def build_context(self, retrieved_docs, max_chars: int = 12000) -> str:
        context_parts = []
        total_chars   = 0
        for doc in retrieved_docs:
            content = doc["content"]
            if total_chars + len(content) > max_chars:
                break
            context_parts.append(content)
            total_chars += len(content)
        return "\n\n".join(context_parts)

    def generate(self, query: str, top_k: int = 20) -> str:
        docs = self.retriever.retrieve(query, top_k=top_k)
        if not docs:
            return "No relevant context found. Please upload a document first."
        context = self.build_context(docs)
        prompt = f"""You are a precise technical assistant.

Use the context below to answer the question clearly and in full sentences.
Ignore any numbers, page numbers, or garbled text in the context.
If the answer is not present, say: "Not found in provided context."

Context:
{context}

Question:
{query}

Answer in clear, complete sentences:"""
        return ask_gemini(prompt)


# ============================================================
#  STARTUP
# ============================================================

print("\n🚀 Starting DocMind AI backend...\n")
os.makedirs(DATA_FOLDER, exist_ok=True)
embedding_manager = EmbeddingManager()
vector_store      = VectorStore()
retriever         = RAGRetriever(vector_store, embedding_manager)
rag_generator     = RAGGenerator(retriever)
print("\n✅ All systems ready!\n")


# ============================================================
#  FASTAPI APP
# ============================================================

app = FastAPI(title="DocMind AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/docmind_app.html")


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        print(f"\n📂 Received file: {file.filename}")
        save_path = os.path.join(DATA_FOLDER, file.filename)
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        print(f"✅ File saved to {save_path}")

        loader    = PyMuPDFLoader(save_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", " "]
        )
        chunks = splitter.split_documents(documents)
        print(f"✅ Split into {len(chunks)} chunks")

        texts      = [chunk.page_content for chunk in chunks]
        embeddings = embedding_manager.generate_embeddings(texts)
        vector_store.add_documents(chunks, embeddings)

        return {"status": "ok", "filename": file.filename, "chunks": len(chunks),
                "message": f"'{file.filename}' indexed successfully!"}
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return {"status": "error", "message": str(e)}


@app.post("/ask")
async def ask(data: dict):
    try:
        query = data.get("query", "").strip()
        print(f"\n❓ Question: {query}")
        if not query:
            return {"answer": "Please type a question.", "source": ""}
        count = vector_store.collection.count()
        if count == 0:
            return {"answer": "No documents indexed yet. Please upload a PDF first.", "source": ""}
        answer = rag_generator.generate(query, top_k=20)
        print(f"✅ Answer generated.")
        return {"answer": answer, "source": "Your indexed documents"}
    except Exception as e:
        print(f"❌ Ask error: {e}")
        return {"answer": f"Something went wrong: {str(e)}", "source": "error"}


@app.get("/status")
def status():
    count = vector_store.collection.count()
    return {"status": "running", "chunks_indexed": count,
            "message": f"Backend running. {count} chunks indexed."}

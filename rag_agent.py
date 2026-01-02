import os
import numpy as np
from typing import List
from PyPDF2 import PdfReader
from openai import OpenAI
from docx import Document as DocxDocument
from pptx import Presentation
import time
import random
from openai import RateLimitError
from typing import List
from typing import List, Tuple, Dict, Any
import hashlib
import pickle


class InMemoryVectorStore:
    """
    Simple in-memory vector store using cosine similarity for document retrieval.
    """
    
    def __init__(self, dimension: int = None):
        self.vectors = []
        self.metadata = []
        self.dimension = dimension
        self.documents_hash = None  # To track if documents have changed
        
    def add_vectors(self, vectors: List[List[float]], metadata: List[Dict[str, Any]]):
        """Add vectors with associated metadata to the store."""
        if not vectors:
            return

        if self.dimension is None:
            self.dimension = len(vectors[0])
            
        for i, vector in enumerate(vectors):
            if len(vector) != self.dimension:
                raise ValueError(f"Vector {i} has dimension {len(vector)}, expected {self.dimension}")
        
        self.vectors.extend(vectors)
        self.metadata.extend(metadata)
        
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Tuple[float, int, Dict[str, Any]]]:
        """
        Search for most similar vectors.
        Returns list of (similarity_score, index, metadata) tuples.
        """
        if not self.vectors:
            return []
            
        similarities = []
        for i, stored_vector in enumerate(self.vectors):
            similarity = self.cosine_similarity(query_vector, stored_vector)
            similarities.append((similarity, i, self.metadata[i]))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        return similarities[:top_k]
    
    def get_vector_count(self) -> int:
        """Return the number of vectors stored."""
        return len(self.vectors)
    
    
    def save_to_disk(self, filepath: str):
        """Save the vector store to disk."""
        data = {
            'vectors': self.vectors,
            'metadata': self.metadata,
            'dimension': self.dimension,
            'documents_hash': self.documents_hash
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"[RAG] Vector store saved to {filepath}")
    
    def load_from_disk(self, filepath: str) -> bool:
        """Load the vector store from disk. Returns True if successful."""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.vectors = data['vectors']
            self.metadata = data['metadata']
            self.dimension = data['dimension']
            self.documents_hash = data.get('documents_hash')
            
            print(f"[RAG] Vector store loaded from {filepath} with {len(self.vectors)} vectors")
            return True
        
        except (FileNotFoundError, pickle.PickleError) as e:
            print(f"Could not load vector store from {filepath}: {e}")
            return False
    
    def set_documents_hash(self, doc_hash: str):
        """Set the hash of the documents used to create this vector store."""
        self.documents_hash = doc_hash


class DSXEmbeddingService:
    def __init__(self):
        self.client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )
        self.model_name = "bge-large:latest"

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        all_embeddings = []
        for i in range(0, len(texts), 32):  # max batch size = 32
            batch = texts[i:i+32]
            retry = 0
            while retry < 5:
                try:
                    resp = self.client.embeddings.create(
                        model=self.model_name,
                        input=batch
                    )
                    all_embeddings.extend([a.embedding for a in resp.data])
                    break
                except RateLimitError:
                    wait_time = 2 ** retry + random.uniform(0, 1)
                    print(f"[RateLimit] Waiting for {wait_time:.2f}s before retrying...")
                    time.sleep(wait_time)
                    retry += 1
                except Exception as e:
                    print(f"[Error] Failed batch {i//32 + 1}: {e}")
                    break
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


class DSXModelService:
    def __init__(self, model_name: str):
        self.client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )
        self.model_name = model_name

    def generate_answer(self, question: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": question}],
                temperature=0.2
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"[ERROR: {str(e)}]"


def calculate_documents_hash(documents: List[str]) -> str:
    """Calculate a hash of all documents to detect changes."""
    combined_text = "".join(documents)
    return hashlib.md5(combined_text.encode()).hexdigest()


def load_documents_from_path(path: str) -> List[str]:
    texts = []
    for root, _, files in os.walk(path):
        for file in files:
            try:
                file_path = os.path.join(root, file)
                if file.endswith(".pdf"):
                    reader = PdfReader(file_path)
                    texts.append("\n".join([p.extract_text() for p in reader.pages if p.extract_text()]))
                elif file.endswith(".docx"):
                    doc = DocxDocument(file_path)
                    texts.append("\n".join([p.text for p in doc.paragraphs if p.text.strip()]))
                elif file.endswith(".pptx"):
                    prs = Presentation(file_path)
                    slide_texts = []
                    for slide in prs.slides:
                        for shape in slide.shapes:
                            if hasattr(shape, "text"):
                                slide_texts.append(shape.text)
                    texts.append("\n".join(slide_texts))
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    return texts


def chunk_text(text: str, max_words=200) -> List[str]:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def embed_in_batches(embedding_service: DSXEmbeddingService, texts: List[str], batch_size=32) -> List[List[float]]:
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        embeddings = embedding_service.embed_texts(batch)
        all_embeddings.extend(embeddings)
    return all_embeddings


def build_or_load_vector_store(embedding_service: DSXEmbeddingService, documents: List[str], 
                               cache_dir: str = "embeddings_cache") -> Tuple[InMemoryVectorStore, List[str]]:
    """
    Build vector store from documents or load from cache if available and documents haven't changed.
    """

    current_hash = calculate_documents_hash(documents)
    cache_filepath = os.path.join(cache_dir, "vector_store.pkl")
    
    vector_store = InMemoryVectorStore()
    loaded = vector_store.load_from_disk(cache_filepath)
    
    if loaded and vector_store.documents_hash == current_hash:
        print("[RAG] Using cached embeddings - documents haven't changed")
        
        # Reconstruct chunks from metadata (since we need to return them)
        all_chunks = [metadata['chunk_text'] for metadata in vector_store.metadata]
        return vector_store, all_chunks
    
    print("[RAG] Building new embeddings - documents changed or no cache found")
    
    all_chunks = []
    chunk_metadata = []

    for doc_index, doc in enumerate(documents):
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)
        
        # Create metadata for each chunk
        for chunk_index, chunk in enumerate(chunks):
            metadata = {
                'doc_id': doc_index,
                'chunk_id': chunk_index,
                'chunk_text': chunk,
                'doc_text': doc[:200] + "..." if len(doc) > 200 else doc
            }
            chunk_metadata.append(metadata)

    print(f"[RAG] Processing {len(all_chunks)} chunks from {len(documents)} documents...")
    
    print("[RAG] Generating embeddings... This may take a while.")
    embeddings = embed_in_batches(embedding_service, all_chunks)
    
    vector_store = InMemoryVectorStore()
    vector_store.add_vectors(embeddings, chunk_metadata)
    vector_store.set_documents_hash(current_hash)
    
    vector_store.save_to_disk(cache_filepath)
    
    print(f"[RAG] Built and cached vector store with {vector_store.get_vector_count()} vectors")
    
    return vector_store, all_chunks


def ask_question(query: str, embedding_service: DSXEmbeddingService, llm_service: DSXModelService,
                 vector_store: InMemoryVectorStore, top_k=5, max_context_words=2000):
    """
    Answers a user query using the in-memory vector store for retrieval.
    """
    
    query_embedding = embedding_service.embed_query(query)

    search_results = vector_store.search(query_embedding, top_k)
    
    if not search_results:
        return "No results found in the provided documents."
    
    summarized_chunks = []
    for similarity_score, chunk_index, metadata in search_results:
        doc_id = metadata['doc_id']
        chunk_text = metadata['chunk_text']
        
        try:
            # Summarize the chunk
            summary = llm_service.generate_answer(chunk_text)
            annotated_summary = f"[Doc {doc_id}] (Similarity: {similarity_score:.3f}) {summary}"
            summarized_chunks.append(annotated_summary)
        except Exception as e:
            print(f"Summarization failed for Doc {doc_id}: {e}")
            # Fallback to original chunk text
            annotated_summary = f"[Doc {doc_id}] (Similarity: {similarity_score:.3f}) {chunk_text[:500]}"
            summarized_chunks.append(annotated_summary)

    # Limit combined context to fit LLM token budget
    limited_chunks = []
    current_words = 0

    for summary in summarized_chunks:
        word_count = len(summary.split())
        if current_words + word_count > max_context_words:
            break
        limited_chunks.append(summary)
        current_words += word_count

    combined_context = "\n---\n".join(limited_chunks)
    print(f"[RAG] Final context size: {current_words} words across {len(limited_chunks)} chunks.")

    strict_prompt = f"""You are an AI assistant. Answer the user's question **using ONLY the context provided below**.

            Context:
            {combined_context}

            Question:
            {query}

            **If the answer is not present in the context, STRICTLY respond with: "No results found in the provided documents."**
        
            Answer:"""

    try:
        response = llm_service.client.chat.completions.create(
            model=llm_service.model_name,
            messages=[{"role": "user", "content": strict_prompt}],
            temperature=0
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"LLM failed to answer due to: {e}"


def run_rag_system_pipeline(user_question: str):
    """
    Main pipeline function using cached embeddings when possible.
    """
    path_to_docs = "documents"  
    cache_dir = "embeddings_cache"
    
    embedding_service = DSXEmbeddingService()
    llm_service = DSXModelService("llama3.2:3b")

    docs = load_documents_from_path(path_to_docs)
    print(f"[RAG] Loaded {len(docs)} documents")
    
    
    vector_store, all_chunks = build_or_load_vector_store(embedding_service, docs, cache_dir)

    answer = ask_question(user_question, embedding_service, llm_service, vector_store)

    return answer

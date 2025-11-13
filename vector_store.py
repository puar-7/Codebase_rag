import faiss #Facebook AI Similarity Search
import numpy as np
import pickle
import json
from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer
from collections import Counter
import re
from code_parser import CodeChunk

# 384 dimensions for "all-MiniLM-L6-v2"
class BM25: #(Best Matching 25)
    """Simple BM25 implementation for keyword search"""
    # k1 controls frequency saturation
    # b controls length normalization (A 5,000-line file that contains the word "routing" once might only be tangentially related to routing.)
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = [] #list of dicts that store term frequencies for each document
        self.idf = {} #dict that stores idf for each word
        self.doc_len = [] #list that stores length of each document
        self.avgdl = 0 #average document length for normalization
        self.documents = [] # list of all i/p docs
    
    def fit(self, documents: List[str]):
        """Fit BM25 on documents"""
        self.documents = documents
        self.doc_len = [len(doc.split()) for doc in documents] #word count 
        self.avgdl = sum(self.doc_len) / len(documents)
        
        # Calculate document frequencies
        df = Counter()
        for doc in documents:
            words = set(doc.lower().split())
            df.update(words) #machine : 3 (#docs)
        
        # Calculate IDF(not the classic one)
        # numerator = How many documents do NOT contain this term? and 0.5 for smoothing and 1 is avoiding negative values
        num_docs = len(documents)
        for word, freq in df.items():
            self.idf[word] = np.log((num_docs - freq + 0.5) / (freq + 0.5) + 1)
    
    def score(self, query: str, doc_id: int) -> float:
        """Calculate BM25 score for a document"""
        score = 0
        doc = self.documents[doc_id].lower() #doc in lowercase
        doc_words = doc.split()
        doc_len = self.doc_len[doc_id]
        
        word_counts = Counter(doc_words)
        query_words = query.lower().split()
        
        #BM25 formula = idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avgdl))
        for word in query_words:
            if word in word_counts:
                freq = word_counts[word]
                idf = self.idf.get(word, 0)#default 0 if word not found
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                score += idf * (numerator / denominator)
        
        return score #higher the score, better the match
    
    def search(self, query: str, k: int = 5) -> List[Tuple[int, float]]:
        """Search for top-k documents"""
        scores = [(i, self.score(query, i)) for i in range(len(self.documents))] #score=α⋅semantic+(1−α)⋅normalized_bm25
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

class VectorStore:#manages FAISS index, BM25 index, and metadata
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embedding_model)
        self.index = None
        self.chunks = []
        self.dimension = None
        self.bm25 = None  #  Keyword search
        self.metadata_index = {}  #  Fast metadata lookup
    
    def build_index(self, chunks: List[CodeChunk]):
        """Build FAISS index and BM25 index from code chunks"""
        print(f"🔨 Building embeddings for {len(chunks)} chunks...")
        
        # Create embeddings for semantic search
        texts = [chunk.content for chunk in chunks]#extracts the raw code strings into simple list.
        embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=32)
        #model processes 32 chunks at a time
        #2d array row = chunk, col = embedding dimension
        
        # Initialize FAISS index with more advanced indexing
        self.dimension = embeddings.shape[1] #1 signifies second element i.e dimension (384 for MiniLM) 
        
        # Use IndexFlatIP for cosine similarity (better for semantic search)
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings) #ecuclidean norm = 1 (demon = 1, so cos similarity = dot product)
        self.index = faiss.IndexFlatIP(self.dimension)#creates faiss index by comparing query vector to every single vector in index(flat)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        self.chunks = chunks
        
        # NEW: Build BM25 index for keyword search
        print(f"📚 Building keyword search index...")
        self.bm25 = BM25()
        self.bm25.fit(texts)
        
        # NEW: Build metadata index for filtering
        self._build_metadata_index()
        
        print(f"✓ Hybrid index built with {self.index.ntotal} vectors")
    
    def _build_metadata_index(self):
        """Build fast lookup index for metadata"""
        self.metadata_index = {
            'functions': {},
            'classes': {},
            'files': {},
            'high_complexity': []
        }
        
        for i, chunk in enumerate(self.chunks):
            # Index by function name
            if chunk.function_name:
                self.metadata_index['functions'][chunk.function_name.lower()] = i
            
            # Index by class name
            if chunk.class_name:
                self.metadata_index['classes'][chunk.class_name.lower()] = i
            
            # Index by file
            if chunk.file_path not in self.metadata_index['files']:
                self.metadata_index['files'][chunk.file_path] = []
            self.metadata_index['files'][chunk.file_path].append(i)
            
            # Index high complexity functions
            if chunk.complexity > 10:
                self.metadata_index['high_complexity'].append(i)
    
    def search(self, query: str, k: int = 5, hybrid: bool = True, 
               semantic_weight: float = 0.7) -> List[Tuple[CodeChunk, float]]:
        """
        Hybrid search combining semantic and keyword search
        
        Args:
            query: Search query
            k: Number of results
            hybrid: Use hybrid search (semantic + keyword)
            semantic_weight: Weight for semantic search (0-1)
        """
        if not self.index:
            raise ValueError("Index not built yet")
        
        if not hybrid:
            # Pure semantic search
            return self._semantic_search(query, k)
        
        # Hybrid search: combine semantic and keyword
        keyword_weight = 1 - semantic_weight
        
        # Get more candidates than needed
        candidate_k = k * 3
        
        # Semantic search(query is converted to embedding and compared in vector space)
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        semantic_scores, semantic_indices = self.index.search(
            query_embedding.astype('float32'), 
            candidate_k
        )
        
        # Keyword search
        keyword_results = self.bm25.search(query, candidate_k)
        
        # Combine scores
        combined_scores = {}
        
        # Add semantic scores
        for score, idx in zip(semantic_scores[0], semantic_indices[0]):
            if idx < len(self.chunks):#to prevent index out of range error
                combined_scores[idx] = semantic_weight * float(score)
        
        # Add keyword scores (normalized) Because faiss scores are already normalized between 0 and 1 but keyword scores are not
        max_keyword_score = max([s for _, s in keyword_results]) if keyword_results else 1
        for idx, score in keyword_results:
            normalized_score = score / max_keyword_score if max_keyword_score > 0 else 0
            if idx in combined_scores:
                combined_scores[idx] += keyword_weight * normalized_score
            else:#if new chunk found only in keyword search
                combined_scores[idx] = keyword_weight * normalized_score
        
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Return top-k results
        results = []
        for idx, score in sorted_results[:k]:
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def _semantic_search(self, query: str, k: int) -> List[Tuple[CodeChunk, float]]:
        """Pure semantic search"""
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def search_by_function(self, function_name: str) -> CodeChunk:
        """Search for a specific function by name"""
        idx = self.metadata_index['functions'].get(function_name.lower())
        if idx is not None:
            return self.chunks[idx]
        return None
    
    def search_by_file(self, file_path: str) -> List[CodeChunk]:
        """Get all chunks from a specific file"""
        indices = self.metadata_index['files'].get(file_path, [])
        return [self.chunks[i] for i in indices]
    
    def get_complex_functions(self, min_complexity: int = 10) -> List[CodeChunk]:
        """Get functions with high cyclomatic complexity"""
        return [
            chunk for chunk in self.chunks 
            if chunk.chunk_type == "function" and chunk.complexity >= min_complexity
        ]
    
    def get_related_chunks(self, chunk: CodeChunk, k: int = 3) -> List[CodeChunk]:
        """Get chunks related to a given chunk (by calls, imports, etc.)"""
        related = []
        
        # Add functions that this chunk calls
        for func_name in chunk.calls:
            related_chunk = self.search_by_function(func_name)
            if related_chunk:
                related.append(related_chunk)
        
        # Add functions that call this chunk
        for func_name in chunk.called_by:
            related_chunk = self.search_by_function(func_name)
            if related_chunk:
                related.append(related_chunk)
        
        return related[:k]
    
    def save_index(self, path: str):
        """Save index, BM25, and chunks to disk"""
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        with open(f"{path}/chunks.pkl", 'wb') as f:
            pickle.dump(self.chunks, f)
        
        with open(f"{path}/bm25.pkl", 'wb') as f:
            pickle.dump(self.bm25, f)
        
        with open(f"{path}/metadata_index.json", 'w') as f:
            # Convert to JSON-serializable format
            metadata_copy = {
                'functions': self.metadata_index['functions'],
                'classes': self.metadata_index['classes'],
                'files': self.metadata_index['files'],
                'high_complexity': self.metadata_index['high_complexity']
            }
            json.dump(metadata_copy, f)
        
        print(f"💾 Index saved to {path}")
    
    def load_index(self, path: str):
        """Load index, BM25, and chunks from disk"""
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        with open(f"{path}/chunks.pkl", 'rb') as f:
            self.chunks = pickle.load(f)
        
        try:
            with open(f"{path}/bm25.pkl", 'rb') as f:
                self.bm25 = pickle.load(f)
        except FileNotFoundError:
            print("⚠️  BM25 index not found, building from scratch...")
            self.bm25 = BM25()
            self.bm25.fit([chunk.content for chunk in self.chunks])
        
        try:
            with open(f"{path}/metadata_index.json", 'r') as f:
                self.metadata_index = json.load(f)
        except FileNotFoundError:
            print("⚠️  Metadata index not found, rebuilding...")
            self._build_metadata_index()
        
        print(f"📂 Index loaded from {path}")
    
    def get_statistics(self) -> Dict:
        """Get statistics about the indexed codebase"""
        stats = {
            'total_chunks': len(self.chunks),
            'functions': len([c for c in self.chunks if c.chunk_type == 'function']),
            'classes': len([c for c in self.chunks if c.chunk_type == 'class']),
            'modules': len([c for c in self.chunks if c.chunk_type == 'module']),
            'files': len(set(c.file_path for c in self.chunks)),
            'avg_complexity': np.mean([c.complexity for c in self.chunks if c.complexity > 0]),
            'high_complexity': len([c for c in self.chunks if c.complexity > 10]),
            'total_dependencies': len(set(dep for c in self.chunks for dep in c.dependencies))
        }
        return stats
import os
import json
from typing import List, Optional
from datetime import datetime # handling timestamping when the index was created.
from code_parser import PythonCodeParser
from vector_store import VectorStore
from llm_client import LLMClient
from config import Config

class CodeRAGSystem:
    #packaged as bundle, easier to handle system state

    def __init__(self): #Constructor (rag = CodeRAGSystem())
        self.parser = PythonCodeParser()  #attaches parser as property
        self.vector_store = VectorStore(Config.EMBEDDING_MODEL)
        self.llm_client = LLMClient()
        self.is_indexed = False # Flag to check if the codebase has been indexed
        self.index_metadata = {} # to store metadata about the index
    
    def index_codebase(self, codebase_path: str, save_path: str = "./index"): #output path for index
        """Index a codebase for RAG queries with enhanced features"""
        print(f" Starting codebase indexing: {codebase_path}")
        print("=" * 60) #visual separator
        
        # Validate path (Prevents indexing non-existent dirs)
        if not os.path.exists(codebase_path):
            raise ValueError(f"Path does not exist: {codebase_path}")
        
        start_time = datetime.now()
        
        # Parse codebase (To get a list of code chunks)
        chunks = self.parser.parse_codebase(codebase_path)
        
        if not chunks:
            raise ValueError("No code chunks found. Check if the path contains Python files.")
        
        # Build vector index (semantic + keyword)
        self.vector_store.build_index(chunks)
        
        # Save index
        os.makedirs(save_path, exist_ok=True ) #avoids error if it exists)
        self.vector_store.save_index(save_path) #saves index files
        
        # Save metadata
        self.index_metadata = {
            'codebase_path': codebase_path,
            'indexed_at': datetime.now().isoformat(), #international standard format string representation
            'num_chunks': len(chunks),
            'index_path': save_path
        }
        
        #Opens file in write mode, dumps dict as indented JSON.
        with open(f"{save_path}/metadata.json", 'w') as f:
            json.dump(self.index_metadata, f, indent=2)
        
        self.is_indexed = True #sets flag to true which  we saw above 
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        
        print("\n" + "=" * 60)
        print(f" Codebase indexing complete! (took {elapsed_time:.2f}s)")
        print("=" * 60)
        
        # Show detailed stats
        self._print_indexing_stats(chunks)
    
    # loads saved index
    def load_index(self, index_path: str = "./index"):
        """Load a previously built index"""
        print(f" Loading index from: {index_path}")
        
        if not os.path.exists(index_path):
            raise ValueError(f"Index path does not exist: {index_path}")
        
        self.vector_store.load_index(index_path)#Loads FAISS, chunks, BM25.
        
        # Load metadata
        try:
            with open(f"{index_path}/metadata.json", 'r') as f:
                self.index_metadata = json.load(f)
                print(f"   Indexed at: {self.index_metadata.get('indexed_at', 'Unknown')}")
                print(f"   Original path: {self.index_metadata.get('codebase_path', 'Unknown')}")
        except FileNotFoundError:
            print("     Metadata not found (older index format)")
        
        self.is_indexed = True
        print(" Index loaded successfully!\n")
    
    def query(self, question: str, top_k: Optional[int] = None, 
              use_hybrid: bool = True, semantic_weight: float = 0.7) -> str:
        """
        Query the codebase and get an answer with enhanced search
        
        Args:
            question: The question to ask
            top_k: Number of chunks to retrieve (default from config)
            use_hybrid: Use hybrid search (semantic + keyword)
            semantic_weight: Weight for semantic search (0-1)
        """
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet. Run index_codebase() or load_index() first.")
        
        top_k = top_k or Config.TOP_K_RESULTS #default if none provided
        
        print(f"\n Query: {question}")
        print("─" * 60)
        
        search_mode = "Hybrid (Semantic + Keyword)" if use_hybrid else "Semantic Only"
        print(f"Search mode: {search_mode}")
        print("Searching for relevant code sections...")
        
        # Retrieve relevant chunks
        relevant_chunks = self.vector_store.search(
            question, 
            k=top_k,
            hybrid=use_hybrid,
            semantic_weight=semantic_weight
        )
        
        if not relevant_chunks:
            return " No relevant code sections found for your query."
        
        print(f" Found {len(relevant_chunks)} relevant sections")
        
        # Show what was found
        print("\n Retrieved sections:")
        for i, (chunk, score) in enumerate(relevant_chunks, 1):
            location = chunk.function_name or chunk.class_name or "module" #if chunk came from function, class, or module
            print(f"   {i}. {location} in {os.path.basename(chunk.file_path)} (score: {score:.3f})")
        
        # Generate answer
        print("\n Generating response...\n")
        answer = self.llm_client.generate_answer(question, relevant_chunks)
        
        return answer
    
    def search_function(self, function_name: str) -> str:
        """Search for a specific function by name"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet.")
        
        chunk = self.vector_store.search_by_function(function_name)
        
        if not chunk:
            return f" Function '{function_name}' not found in the codebase."
        
        response = f" Found function: {function_name}\n\n"
        response += f" File: {chunk.file_path}\n"
        response += f" Lines: {chunk.start_line}-{chunk.end_line}\n"
        response += f" Complexity: {chunk.complexity}\n\n"
        
        if chunk.calls: #functions it calls
            response += f" Calls: {', '.join(chunk.calls[:10])}\n"
        if chunk.called_by: #functions that call it
            response += f" Called by: {', '.join(chunk.called_by[:10])}\n"
        
        response += f"\n Code:\n{chunk.content}\n"
        
        return response
    
    def analyze_complexity(self, threshold: int = 10):
        """Analyze code complexity and identify complex functions"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet.")
        
        complex_functions = self.vector_store.get_complex_functions(threshold) #list of chunks
        
        if not complex_functions:
            return f" No functions found with complexity >= {threshold}"
        
        response = f"  Found {len(complex_functions)} functions with complexity >= {threshold}:\n\n"
        
        # Sort by complexity
        complex_functions.sort(key=lambda x: x.complexity, reverse=True)
        
        for i, chunk in enumerate(complex_functions[:20], 1):  # Top 20 most complex
            response += f"{i}. {chunk.function_name} "
            response += f"(complexity: {chunk.complexity}) - {chunk.file_path}\n"
        
        # Generate AI analysis of most complex function
        if complex_functions:
            print("\n Analyzing most complex function...\n")
            most_complex = complex_functions[0]
            analysis = self.llm_client.generate_answer(
                f"Analyze the complexity of this function and suggest improvements: {most_complex.function_name}",
                [(most_complex, 1.0)]
            )
            response += f"\n AI Analysis of most complex function:\n{analysis}\n"
        
        return response
    
    def get_codebase_summary(self, focus: str = "general") -> str:
        """Get an AI-generated summary of the codebase"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet.")
        
        print(f" Generating codebase summary (focus: {focus})...\n")
        
        # Get a representative sample of chunks
        all_chunks = self.vector_store.chunks
        
        # Include: all modules, key classes, and important functions
        modules = [c for c in all_chunks if c.chunk_type == 'module']
        classes = [c for c in all_chunks if c.chunk_type == 'class']
        functions = sorted(
            [c for c in all_chunks if c.chunk_type == 'function'],
            key=lambda x: x.complexity,
            reverse=True
        )[:10]  # Basically we find the top 10 complex functions
        
        sample_chunks = modules + classes + functions
        
        summary = self.llm_client.generate_summary(sample_chunks, focus)
        
        return summary
    
    def find_related_code(self, function_or_class: str, depth: int = 2) -> str:
        """Find code related to a given function or class"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet.")
        
        # Find the starting chunk
        chunk = self.vector_store.search_by_function(function_or_class)
        if not chunk:
            return f" '{function_or_class}' not found in the codebase."
        
        response = f" Related code for: {function_or_class}\n\n"
        
        # Get related chunks
        related = self.vector_store.get_related_chunks(chunk, k=5)
        
        if related:
            response += " Directly related:\n"
            for i, rel_chunk in enumerate(related, 1): #up to 5 related chunks
                name = rel_chunk.function_name or rel_chunk.class_name
                response += f"   {i}. {name} in {os.path.basename(rel_chunk.file_path)}\n"
        else:
            response += "No directly related code found.\n"
        
        return response
    
    def get_statistics(self) -> str:
        """Get detailed statistics about the indexed codebase"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet.")
        
        stats = self.vector_store.get_statistics()
        
        response = "\n CODEBASE STATISTICS\n"
        response += "=" * 60 + "\n\n"
        response += f" Files: {stats['files']}\n"
        response += f" Total Chunks: {stats['total_chunks']}\n"
        response += f"   ├─ Functions: {stats['functions']}\n"
        response += f"   ├─ Classes: {stats['classes']}\n"
        response += f"   └─ Modules: {stats['modules']}\n\n"
        response += f" Complexity:\n"
        response += f"   ├─ Average: {stats['avg_complexity']:.1f}\n"
        response += f"   └─ High complexity (>10): {stats['high_complexity']}\n\n"
        response += f" External Dependencies: {stats['total_dependencies']}\n"
        
        return response
    
    def _print_indexing_stats(self, chunks: List):
        """Print detailed statistics about the indexed codebase"""
        stats = {
            'total_chunks': len(chunks),
            'functions': len([c for c in chunks if c.chunk_type == 'function']),
            'classes': len([c for c in chunks if c.chunk_type == 'class']),
            'modules': len([c for c in chunks if c.chunk_type == 'module']),
            'files': len(set(c.file_path for c in chunks))
        }
        
        # Calculate complexity stats
        complexities = [c.complexity for c in chunks if c.complexity > 0]
        avg_complexity = sum(complexities) / len(complexities) if complexities else 0
        high_complexity = len([c for c in chunks if c.complexity > 10])
        
        # Get unique dependencies
        all_deps = set(dep for chunk in chunks for dep in chunk.dependencies)
        
        print("\n INDEXING STATISTICS:")
        print(f"    Files processed: {stats['files']}")
        print(f"    Total chunks: {stats['total_chunks']}")
        print(f"      ├─ Functions: {stats['functions']}")
        print(f"      ├─ Classes: {stats['classes']}")
        print(f"      └─ Modules: {stats['modules']}")
        print(f"    Average complexity: {avg_complexity:.1f}")
        print(f"     High complexity functions: {high_complexity}")
        print(f"    External dependencies: {len(all_deps)}")
        
        if all_deps:
            print(f"\n   Top dependencies: {', '.join(sorted(list(all_deps))[:8])}")
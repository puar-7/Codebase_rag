import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Configuration for Code RAG System"""
    
    # API Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # Model Configuration
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2") #6layers, 384-dim and 80MB (no api needed, can run locally)
    # Options: all-MiniLM-L6-v2 (fast, good), all-mpnet-base-v2 (better, slower)
    
    LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-chat-v3.1:free")
    # Options: 
   
    # - openai/gpt-4 ( paid)
    # - openai/gpt-3.5-turbo (fast, paid)
    
    
    # Search Configuration
    TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))
    # Number of code chunks to retrieve per query
    
    USE_HYBRID_SEARCH = os.getenv("USE_HYBRID_SEARCH", "true").lower() == "true"
    # Enable hybrid search (semantic + keyword)
    
    SEMANTIC_WEIGHT = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
    # Weight for semantic vs keyword search (0.0 = pure keyword, 1.0 = pure semantic)
    
    # LLM Configuration
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4000"))
    # Maximum tokens for LLM response
    
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))
    # LLM temperature (lower = more deterministic)
    #Lower temp = more focused, great for factual/code answers
    
    # Parsing Configuration
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    # Number of characters to overlap between chunks, preserves continuity across chunk boundaries
    
    CONTEXT_LINES_BEFORE = int(os.getenv("CONTEXT_LINES_BEFORE", "3"))
    # Lines of context before function/class
    
    CONTEXT_LINES_AFTER = int(os.getenv("CONTEXT_LINES_AFTER", "3"))
    # Lines of context after function/class, to reduce hallucinations from isolated snippets
    
    # Complexity Thresholds
    HIGH_COMPLEXITY_THRESHOLD = int(os.getenv("HIGH_COMPLEXITY_THRESHOLD", "10"))
    # Cyclomatic complexity threshold for "high complexity" warning
    
    # Performance Configuration
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
    # Batch size for embedding generation(higher value speeds indexing but uses more memory)
    
    # File Filtering
    EXCLUDED_DIRS = [
        '__pycache__', 'node_modules', 'venv', '.venv', 'env',
        'dist', 'build', '.git', '.pytest_cache', '.mypy_cache',
        'htmlcov', '.tox', 'eggs', '.eggs'
    ]
    
    EXCLUDED_FILES = [
        '__init__.py',  # Often empty or minimal
        'setup.py',     # Usually boilerplate
    ]
    
    # Feature Flags
    ENABLE_RELATIONSHIP_TRACKING = os.getenv("ENABLE_RELATIONSHIP_TRACKING", "true").lower() == "true"
    ENABLE_COMPLEXITY_ANALYSIS = os.getenv("ENABLE_COMPLEXITY_ANALYSIS", "true").lower() == "true"
    
    @classmethod
    def validate(cls):
        """Validate configuration"""
        errors = [] #builds an error list to show all issues at once
        
        if not cls.OPENAI_API_KEY: #cls is a convention, used to refer to class itself(like self for instances)
            errors.append("OPENAI_API_KEY not set in environment variables")
        
        if cls.SEMANTIC_WEIGHT < 0 or cls.SEMANTIC_WEIGHT > 1:
            errors.append("SEMANTIC_WEIGHT must be between 0 and 1")
        
        if cls.TOP_K_RESULTS < 1:
            errors.append("TOP_K_RESULTS must be at least 1")
        
        if errors:
            raise ValueError("Configuration errors:\n" + "\n".join(f"- {e}" for e in errors))
    
    @classmethod #to call without instanting the class
    def print_config(cls):
        """Print current configuration"""
        print("\n⚙️  CONFIGURATION:")
        print("=" * 60)
        print(f"Embedding Model: {cls.EMBEDDING_MODEL}")
        print(f"LLM Model: {cls.LLM_MODEL}")
        print(f"Top-K Results: {cls.TOP_K_RESULTS}")
        print(f"Hybrid Search: {cls.USE_HYBRID_SEARCH}")
        print(f"Semantic Weight: {cls.SEMANTIC_WEIGHT}")
        print(f"Max Tokens: {cls.MAX_TOKENS}")
        print(f"Temperature: {cls.TEMPERATURE}")
        print(f"High Complexity Threshold: {cls.HIGH_COMPLEXITY_THRESHOLD}")
        print("=" * 60 + "\n")

# Validate on import
try:
    Config.validate()
except ValueError as e:
    print(f"⚠️  Configuration Warning: {e}") #instead of crashing, just warn
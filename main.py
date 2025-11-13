import argparse #command-line argument parsing
import sys
from code_rag import CodeRAGSystem

def main():
    parser = argparse.ArgumentParser(
        description="Code RAG System - Understand codebases with AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,#preserves line breaks
        epilog="""
Examples:
  # Index a codebase
  python main.py --index ./my_project --save ./my_index
  
  # Load and query
  python main.py --load ./my_index --query "How does authentication work?"
  
  # Interactive mode
  python main.py --load ./my_index --interactive
  
  # Get codebase statistics
  python main.py --load ./my_index --stats
  
  # Find complex functions
  python main.py --load ./my_index --complexity 15
        """
    )
    
    # Indexing options
    parser.add_argument('--index', type=str, help='Path to codebase to index')
    parser.add_argument('--save', type=str, default='./index', help='Path to save index (default: ./index)')
    parser.add_argument('--load', type=str, help='Path to load existing index from')
    
    # Query options
    parser.add_argument('--query', type=str, help='Question to ask about the codebase')
    parser.add_argument('--function', type=str, help='Search for a specific function by name')
    parser.add_argument('--related', type=str, help='Find code related to a function/class')
    
    # Analysis options
    parser.add_argument('--stats', action='store_true', help='Show codebase statistics')
    parser.add_argument('--summary', action='store_true', help='Generate AI summary of codebase')
    parser.add_argument('--complexity', type=int, metavar='THRESHOLD', 
                       help='Find functions with complexity >= threshold')
    
    # Search options
    parser.add_argument('--top-k', type=int, default=5, help='Number of results to retrieve (default: 5)')
    parser.add_argument('--no-hybrid', action='store_true', help='Disable hybrid search (use semantic only)')
    parser.add_argument('--semantic-weight', type=float, default=0.7, 
                       help='Weight for semantic search in hybrid mode (default: 0.7)')
    
    # Mode options
    parser.add_argument('--interactive', action='store_true', help='Start interactive mode')
    
    args = parser.parse_args()
    
    rag_system = CodeRAGSystem()
    
    # Index codebase if requested
    if args.index:
        try:
            rag_system.index_codebase(args.index, args.save)
            print(f"\n Tip: Load this index with: python main.py --load {args.save}")
        except Exception as e:
            print(f" Error indexing codebase: {e}")
            return
    
    # Load existing index if requested
    if args.load:
        try:
            rag_system.load_index(args.load)
        except Exception as e:
            print(f" Error loading index: {e}")
            return
    
    # Check if system is ready for queries
    if not rag_system.is_indexed and any([args.query, args.function, args.stats, 
                                          args.summary, args.complexity, args.related, 
                                          args.interactive]):
        print(" Please index a codebase first using --index or --load")
        return
    
    # Handle statistics
    if args.stats:
        print(rag_system.get_statistics())
        return
    
    # Handle complexity analysis
    if args.complexity:
        print(rag_system.analyze_complexity(args.complexity))
        return
    
    # Handle summary
    if args.summary:
        summary = rag_system.get_codebase_summary()
        print("\n" + "="*80)
        print(" CODEBASE SUMMARY")
        print("="*80)
        print(summary)
        return
    
    # Handle function search
    if args.function:
        result = rag_system.search_function(args.function)
        print("\n" + "="*80)
        print(result)
        return
    
    # Handle related code search
    if args.related:
        result = rag_system.find_related_code(args.related)
        print("\n" + "="*80)
        print(result)
        return
    
    # Handle single query
    if args.query:
        try:
            answer = rag_system.query(
                args.query, 
                top_k=args.top_k,
                use_hybrid=not args.no_hybrid,
                semantic_weight=args.semantic_weight
            )
            print("\n" + "="*80)
            print(" ANSWER:")
            print("="*80)
            print(answer)
        except Exception as e:
            print(f" Error processing query: {e}")
        return
    
    # Interactive mode
    if args.interactive:
        run_interactive_mode(rag_system, args)
        return
    
    # Show help if no arguments provided
    if not any([args.index, args.load]):
        parser.print_help()

def run_interactive_mode(rag_system, args):
    """Run interactive Q&A mode with enhanced features"""
    print("\n" + "="*80)
    print(" CODE RAG SYSTEM - INTERACTIVE MODE")
    print("="*80)
    print("\nCommands:")
    print("   Ask any question about the codebase")
    print("  /stats        - Show codebase statistics")
    print("  /summary      - Generate codebase summary")
    print("  /complex [N]  - Find functions with complexity >= N")
    print("  /function <name> - Search for a specific function")
    print("  /related <name>  - Find related code")
    print("  /help         - Show this help")
    print("  /quit or /exit - Exit interactive mode")
    print("\n" + "="*80)
    
    while True:
        try:
            question = input("\n Your question: ").strip()
            
            if not question:
                continue
            
            # Handle commands
            if question.lower() in ['/quit', '/exit', '/q']:
                break
            
            elif question.lower() == '/help':
                print("\n Available Commands:")
                print("  /stats        - Show codebase statistics")
                print("  /summary      - Generate codebase summary")
                print("  /complex [N]  - Find functions with complexity >= N")
                print("  /function <name> - Search for a specific function")
                print("  /related <name>  - Find related code")
                print("  /quit         - Exit")
                continue
            
            elif question.lower() == '/stats':
                print(rag_system.get_statistics())
                continue
            
            elif question.lower() == '/summary':
                summary = rag_system.get_codebase_summary()
                print("\n" + "="*60)
                print(" CODEBASE SUMMARY")
                print("="*60)
                print(summary)
                continue
            
            elif question.lower().startswith('/complex'):
                parts = question.split()
                threshold = int(parts[1]) if len(parts) > 1 else 10
                print(rag_system.analyze_complexity(threshold))
                continue
            
            elif question.lower().startswith('/function '):
                func_name = question[10:].strip()
                result = rag_system.search_function(func_name)
                print("\n" + "="*60)
                print(result)
                continue
            
            elif question.lower().startswith('/related '):
                name = question[9:].strip()
                result = rag_system.find_related_code(name)
                print("\n" + "="*60)
                print(result)
                continue
            
            # Regular query
            answer = rag_system.query(
                question,
                top_k=args.top_k,
                use_hybrid=not args.no_hybrid,
                semantic_weight=args.semantic_weight
            )
            print("\n" + "="*60)
            print(" ANSWER:")
            print("="*60)
            print(answer)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f" Error: {e}")
    
    print("\n" + "="*80)
    print(" Thanks for using Code RAG System! Goodbye!")
    print("="*80)

if __name__ == "__main__":
    main()
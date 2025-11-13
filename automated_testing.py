"""
Automated Testing Script for Code RAG System
Runs comprehensive tests and saves results to a structured text file
"""

import subprocess
import time
import json
from datetime import datetime
import os
import sys
import traceback

# Configuration
# !!! IMPORTANT: UPDATE THIS PATH BEFORE RUNNING !!!
PROJECT_DIR = r"C:\Users\puar4\OneDrive\Desktop\Nishtant_git\RAG-Codebase"
INDEX_PATH = "index"
OUTPUT_FILE = "test_results.txt"
DELAY_BETWEEN_QUERIES = 15  # 15 seconds between queries (safe for API)
DELAY_BETWEEN_SECTIONS = 20  # 20 seconds between test sections

def run_command(command, description):
    """
    Run a command and capture output with proper encoding handling.
    """
    print(f"\n{'='*80}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print(f"{'='*80}\n")
    
    try:
        # Run command from PROJECT_DIR with proper path
        # FIX: Set encoding to utf-8 and handle errors gracefully
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding='utf-8',  # FIX: Force UTF-8 encoding instead of cp1252
            errors='replace',  # FIX: Replace problematic characters with �
            timeout=300,  # 5 minute timeout per query (increased for slow API calls)
            cwd=PROJECT_DIR  # CRITICAL: Run from correct directory
        )
        
        # Use stdout if present, otherwise use stderr. Fallback to a message.
        output = result.stdout if result.stdout else (result.stderr if result.stderr else "No output or error captured.")
        
        return {
            'command': command,
            'description': description,
            'output': output,
            'return_code': result.returncode,
            'timestamp': datetime.now().isoformat()
        }
    except subprocess.TimeoutExpired as e:
        # FIX: Try to get partial output if available
        partial_output = ""
        try:
            if e.stdout:
                partial_output += "STDOUT:\n" + e.stdout.decode('utf-8', errors='replace') + "\n\n"
            if e.stderr:
                partial_output += "STDERR:\n" + e.stderr.decode('utf-8', errors='replace')
        except:
            partial_output = "(Could not capture partial output)"
        
        return {
            'command': command,
            'description': description,
            'output': f"ERROR: Command timed out after 300 seconds\n\nPartial Output:\n{partial_output}",
            'return_code': -1,
            'timestamp': datetime.now().isoformat()
        }
    except Exception as e:
        return {
            'command': command,
            'description': description,
            'output': f"FATAL ERROR DURING EXECUTION: {str(e)}\n\n{traceback.format_exc()}",
            'return_code': -1,
            'timestamp': datetime.now().isoformat()
        }

def write_result(f, result, section_num=None):
    """
    Write a single result to the output file.
    """
    if section_num:
        f.write(f"\n{'#'*80}\n")
        f.write(f"# TEST {section_num}: {result['description']}\n")
        f.write(f"{'#'*80}\n\n")
    else:
        f.write(f"\n{'-'*80}\n")
        f.write(f"Test: {result['description']}\n")
        f.write(f"{'-'*80}\n\n")
    
    f.write(f"Command: {result['command']}\n")
    f.write(f"Timestamp: {result['timestamp']}\n")
    f.write(f"Return Code: {result['return_code']}\n\n")
    f.write(f"OUTPUT:\n")
    # Check if 'output' is a string before writing
    output_str = str(result['output']) if result['output'] is not None else "No output available."
    f.write(f"{output_str}\n")
    f.write(f"\n{'='*80}\n\n")
    f.flush()  # Ensure it's written immediately

# Define a global variable to store the path for the final print statement
global_output_path = "" 

def main():
    """
    Main testing pipeline
    """
    global global_output_path
    
    start_time = datetime.now()
    
    print("\n" + "="*80)
    print("CODE RAG SYSTEM - AUTOMATED TESTING")
    print("="*80)
    print(f"Start Time: {start_time}")
    print(f"Project Directory: {PROJECT_DIR}")
    print(f"Output File: {OUTPUT_FILE}")
    print(f"Index Path: {INDEX_PATH}")
    print(f"Delay Between Queries: {DELAY_BETWEEN_QUERIES} seconds")
    print(f"Timeout Per Query: 300 seconds (5 minutes)")
    print("="*80 + "\n")
    
    # --- Path Validation ---
    
    # Check if project directory exists
    if not os.path.isdir(PROJECT_DIR):
        print(f"ERROR: Project directory '{PROJECT_DIR}' does not exist or is not a directory!")
        print("Please update PROJECT_DIR in the script.")
        sys.exit(1)
    
    # Check if main.py exists
    main_py_path = os.path.join(PROJECT_DIR, "main.py")
    if not os.path.exists(main_py_path):
        print(f"ERROR: main.py not found at '{main_py_path}'!")
        print("Please ensure main.py is in the PROJECT_DIR.")
        sys.exit(1)
    
    # Check if index exists
    index_full_path = os.path.join(PROJECT_DIR, INDEX_PATH)
    if not os.path.exists(index_full_path):
        print(f"ERROR: Index path '{index_full_path}' does not exist!")
        print("Please create the index first by running the RAG system's indexing command.")
        sys.exit(1)
    
    print("✓ All paths validated successfully!")
    print("✓ UTF-8 encoding configured")
    print("✓ Error handling enabled\n")
    
    # Open output file in PROJECT_DIR
    global_output_path = os.path.join(PROJECT_DIR, OUTPUT_FILE)
    
    with open(global_output_path, 'w', encoding='utf-8') as f:
        # Write header
        f.write("="*80 + "\n")
        f.write("CODE RAG SYSTEM - AUTOMATED TEST RESULTS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Test Start Time: {start_time}\n")
        f.write(f"Project Directory: {PROJECT_DIR}\n")
        f.write(f"Index Path: {INDEX_PATH}\n")
        f.write(f"Delay Between Queries: {DELAY_BETWEEN_QUERIES} seconds\n")
        f.write(f"Timeout Per Query: 300 seconds\n\n")
        f.write("="*80 + "\n\n")
        
        # ===================================================================
        # PHASE 0: Get System Statistics
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 0: SYSTEM STATISTICS\n")
        f.write("#"*80 + "\n\n")
        
        result = run_command(
            f"python main.py --load {INDEX_PATH} --stats",
            "Get Codebase Statistics"
        )
        write_result(f, result)
        
        print(f"\n⏳ Phase 0 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 1...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 1: Functional Understanding Queries (8 queries)
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 1: FUNCTIONAL UNDERSTANDING QUERIES (8 queries)\n")
        f.write("#"*80 + "\n\n")
        
        functional_queries = [
            "How does Flask handle routing and URL mapping?",
            "Explain how the request context works in Flask",
            "How does Flask implement the application factory pattern?",
            "How does Flask handle cookies and sessions?",
            "Explain the Blueprint architecture in Flask",
            "How does Flask process template rendering?",
            "How does Flask handle before and after request hooks?",
            "Explain Flask's error handling mechanism"
        ]
        
        for i, query in enumerate(functional_queries, 1):
            print(f"📝 Running query {i}/8 in Phase 1...")
            result = run_command(
                f'python main.py --load {INDEX_PATH} --query "{query}"',
                f"Functional Query {i}: {query}"
            )
            write_result(f, result, f"1.{i}")
            
            if i < len(functional_queries):
                print(f"⏳ Waiting {DELAY_BETWEEN_QUERIES}s before next query...")
                time.sleep(DELAY_BETWEEN_QUERIES)
        
        print(f"\n⏳ Phase 1 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 2...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 2: Code Location Queries (5 queries)
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 2: CODE LOCATION QUERIES (5 queries)\n")
        f.write("#"*80 + "\n\n")
        
        location_queries = [
            "Where is the Blueprint class defined?",
            "Which file contains error handling for HTTP exceptions?",
            "Where is the routing decorator implemented?",
            "Which file handles session management?",
            "Where is the template rendering logic?"
        ]
        
        for i, query in enumerate(location_queries, 1):
            print(f"📍 Running query {i}/5 in Phase 2...")
            result = run_command(
                f'python main.py --load {INDEX_PATH} --query "{query}"',
                f"Location Query {i}: {query}"
            )
            write_result(f, result, f"2.{i}")
            
            if i < len(location_queries):
                print(f"⏳ Waiting {DELAY_BETWEEN_QUERIES}s before next query...")
                time.sleep(DELAY_BETWEEN_QUERIES)
        
        print(f"\n⏳ Phase 2 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 3...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 3: Code Quality Queries (4 queries)
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 3: CODE QUALITY QUERIES (4 queries)\n")
        f.write("#"*80 + "\n\n")
        
        quality_queries = [
            "Which functions have the highest complexity?",
            "Are there any potential security issues in request handling?",
            "What are the most complex parts of the routing system?",
            "Identify functions that might benefit from refactoring"
        ]
        
        for i, query in enumerate(quality_queries, 1):
            print(f"🔍 Running query {i}/4 in Phase 3...")
            result = run_command(
                f'python main.py --load {INDEX_PATH} --query "{query}"',
                f"Quality Query {i}: {query}"
            )
            write_result(f, result, f"3.{i}")
            
            if i < len(quality_queries):
                print(f"⏳ Waiting {DELAY_BETWEEN_QUERIES}s before next query...")
                time.sleep(DELAY_BETWEEN_QUERIES)
        
        print(f"\n⏳ Phase 3 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 4...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 4: Architectural Queries (3 queries)
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 4: ARCHITECTURAL QUERIES (3 queries)\n")
        f.write("#"*80 + "\n\n")
        
        architectural_queries = [
            "What is the overall architecture of Flask?",
            "How do Flask components interact with each other?",
            "Explain Flask's design patterns and principles"
        ]
        
        for i, query in enumerate(architectural_queries, 1):
            print(f"🏗️ Running query {i}/3 in Phase 4...")
            result = run_command(
                f'python main.py --load {INDEX_PATH} --query "{query}"',
                f"Architectural Query {i}: {query}"
            )
            write_result(f, result, f"4.{i}")
            
            if i < len(architectural_queries):
                print(f"⏳ Waiting {DELAY_BETWEEN_QUERIES}s before next query...")
                time.sleep(DELAY_BETWEEN_QUERIES)
        
        print(f"\n⏳ Phase 4 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 5...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 5: Special Commands Testing
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 5: SPECIAL COMMANDS TESTING\n")
        f.write("#"*80 + "\n\n")
        
        print("⚙️ Running special commands...")
        
        # Complexity analysis
        result = run_command(
            f"python main.py --load {INDEX_PATH} --complexity 10",
            "Find High Complexity Functions (C >= 10)"
        )
        write_result(f, result, "5.1")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Even higher complexity
        result = run_command(
            f"python main.py --load {INDEX_PATH} --complexity 15",
            "Find Very High Complexity Functions (C >= 15)"
        )
        write_result(f, result, "5.2")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Function search
        result = run_command(
            f"python main.py --load {INDEX_PATH} --function render_template",
            "Search for 'render_template' function"
        )
        write_result(f, result, "5.3")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Related code search
        result = run_command(
            f"python main.py --load {INDEX_PATH} --related Flask",
            "Find code related to 'Flask' class"
        )
        write_result(f, result, "5.4")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Summary generation
        result = run_command(
            f"python main.py --load {INDEX_PATH} --summary",
            "Generate Codebase Summary"
        )
        write_result(f, result, "5.5")
        
        print(f"\n⏳ Phase 5 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 6...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 6: Hybrid Search Comparison
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 6: HYBRID SEARCH COMPARISON\n")
        f.write("#"*80 + "\n\n")
        
        print("🔬 Testing hybrid search modes...")
        
        test_query = "How does Flask routing work?"
        
        # Pure semantic (alpha = 1.0)
        result = run_command(
            f'python main.py --load {INDEX_PATH} --query "{test_query}" --semantic-weight 1.0',
            "Pure Semantic Search (α=1.0)"
        )
        write_result(f, result, "6.1")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Hybrid (alpha = 0.7, default)
        result = run_command(
            f'python main.py --load {INDEX_PATH} --query "{test_query}" --semantic-weight 0.7',
            "Hybrid Search (α=0.7, default)"
        )
        write_result(f, result, "6.2")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Keyword-heavy (alpha = 0.3)
        result = run_command(
            f'python main.py --load {INDEX_PATH} --query "{test_query}" --semantic-weight 0.3',
            "Keyword-Heavy Search (α=0.3)"
        )
        write_result(f, result, "6.3")
        
        print(f"\n⏳ Phase 6 complete. Waiting {DELAY_BETWEEN_SECTIONS}s before Phase 7...\n")
        time.sleep(DELAY_BETWEEN_SECTIONS)
        
        # ===================================================================
        # PHASE 7: Edge Cases and Error Handling
        # ===================================================================
        f.write("\n" + "#"*80 + "\n")
        f.write("# PHASE 7: EDGE CASES AND ERROR HANDLING\n")
        f.write("#"*80 + "\n\n")
        
        print("🧪 Testing edge cases...")
        
        # Non-existent function
        result = run_command(
            f"python main.py --load {INDEX_PATH} --function nonexistent_function_xyz",
            "Test: Non-existent function search"
        )
        write_result(f, result, "7.1")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Very broad query
        result = run_command(
            f'python main.py --load {INDEX_PATH} --query "Tell me about Flask"',
            "Test: Very broad/ambiguous query"
        )
        write_result(f, result, "7.2")
        time.sleep(DELAY_BETWEEN_QUERIES)
        
        # Very specific query
        result = run_command(
            f'python main.py --load {INDEX_PATH} --query "What does the add_url_rule function do?"',
            "Test: Very specific technical query"
        )
        write_result(f, result, "7.3")
        
        # ===================================================================
        # Write Summary
        # ===================================================================
        end_time = datetime.now()
        duration = end_time - start_time
        
        f.write("\n\n" + "="*80 + "\n")
        f.write("TEST EXECUTION SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Start Time: {start_time}\n")
        f.write(f"End Time: {end_time}\n")
        f.write(f"Total Duration: {duration}\n\n")
        f.write(f"Total Tests Run: 33\n")
        f.write(f"  - Phase 0 (Stats): 1\n")
        f.write(f"  - Phase 1 (Functional): 8\n")
        f.write(f"  - Phase 2 (Location): 5\n")
        f.write(f"  - Phase 3 (Quality): 4\n")
        f.write(f"  - Phase 4 (Architectural): 3\n")
        f.write(f"  - Phase 5 (Commands): 5\n")
        f.write(f"  - Phase 6 (Hybrid Comparison): 3\n")
        f.write(f"  - Phase 7 (Edge Cases): 3\n\n")
        f.write("="*80 + "\n")
    
    # Final summary to console
    print("\n" + "="*80)
    print("✅ TESTING COMPLETE! 🎉")
    print("="*80)
    print(f"Start Time: {start_time}")
    print(f"End Time: {end_time}")
    print(f"Duration: {duration}")
    print(f"Results saved to: {global_output_path}")
    print("="*80 + "\n")
    
    print(f"📋 Next steps:")
    print(f"1. Review the results in '{OUTPUT_FILE}'")
    print(f"2. Count successful queries vs. failed ones")
    print(f"3. Note down 2-3 interesting observations")
    print(f"4. Run: python analyze_results.py")
    print(f"5. Send test_results.txt back for LaTeX integration\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Testing interrupted by user!")
        # If the script is interrupted, the global_output_path might not be set
        final_output_path = global_output_path if global_output_path else os.path.join(PROJECT_DIR, OUTPUT_FILE)
        print(f"Partial results may be available in: {final_output_path}\n")
        sys.exit(130)  # Standard exit code for Ctrl+C
    except Exception as e:
        print("\n\n" + "="*80)
        print("❌ A FATAL ERROR OCCURRED!")
        print("="*80)
        print(f"Error: {e}")
        traceback.print_exc()
        print("="*80 + "\n")
        sys.exit(1)
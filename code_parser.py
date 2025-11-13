import ast
import os
from typing import List, Dict, Any, Set
from dataclasses import dataclass, field #autogenerates init, repr, etc.

@dataclass
class CodeChunk:
    content: str #actual code text
    file_path: str
    start_line: int
    end_line: int
    function_name: str
    class_name: str
    chunk_type: str  # 'function', 'class', 'module'
    imports: List[str]
    metadata: Dict[str, Any] #additional metadata like docstrings, args, complexity
   # Relationship tracking (call graph, dependencies)
    calls: List[str] = field(default_factory=list)  # Functions this calls
    called_by: List[str] = field(default_factory=list)  # Functions that call this (field is used to avoid mutable default arguments)
    dependencies: List[str] = field(default_factory=list)  # External dependencies
    complexity: int = 0  # Cyclomatic complexity

class PythonCodeParser:
    def __init__(self):
        self.chunks = []
        self.function_map = {}  # Map of function names to their chunks
        self.call_graph = {}  # Track function calls
    
    def parse_codebase(self, codebase_path: str) -> List[CodeChunk]:
        """Parse entire codebase and extract meaningful chunks with relationships"""
        chunks = []
        
        print("🔍 Phase 1: Parsing files...")
        for root, dirs, files in os.walk(codebase_path):
            # Skip common non-relevant directories
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in [
                '__pycache__', 'node_modules', 'venv', '.venv', 'env', 
                'dist', 'build', '.git', '.pytest_cache'
            ]]
            
            for file in files:
                if file.endswith('.py'):
                    file_path = os.path.join(root, file)
                    file_chunks = self._parse_file(file_path)
                    chunks.extend(file_chunks)
        
        print(f"✓ Parsed {len(chunks)} code chunks")
        
        # Build relationships between chunks
        print("🔗 Phase 2: Building code relationships...")
        self._build_relationships(chunks)
        
        return chunks
    
    def _parse_file(self, file_path: str) -> List[CodeChunk]:
        """Parse a single Python file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            tree = ast.parse(content) #any syntax errors will be caught here
            chunks = []
            lines = content.split('\n')
            
            # Extract imports at file level
            imports = self._extract_imports(tree)
            
            # Parse classes and functions (when a function node is found, build a function chunk; when a class node is found, build a class chunk.)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    chunk = self._create_function_chunk(node, lines, file_path, imports, tree)
                    if chunk:
                        chunks.append(chunk)
                        self.function_map[chunk.function_name] = chunk
                elif isinstance(node, ast.ClassDef):
                    chunk = self._create_class_chunk(node, lines, file_path, imports)
                    if chunk:
                        chunks.append(chunk)
            
            # If file has module-level code, create a module chunk
            module_chunk = self._create_module_chunk(content, file_path, imports)
            if module_chunk:
                chunks.append(module_chunk)
            
            return chunks
            
        except Exception as e:
            print(f"⚠️  Error parsing {file_path}: {e}")
            return []
    
    def _extract_imports(self, tree: ast.AST) -> List[str]:
        """Extract all imports from the AST"""
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imports.append(f"from {module} import {alias.name}")
        return imports
    
    def _extract_function_calls(self, node: ast.FunctionDef) -> List[str]:
        """Extract all function calls within a function"""
        calls = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.append(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.append(child.func.attr)
        return list(set(calls))  # Remove duplicates
    
    def _calculate_complexity(self, node: ast.FunctionDef) -> int:
        """Calculate cyclomatic complexity of a function"""
        complexity = 1  # Base complexity
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.ExceptHandler)):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1
        return complexity
    
    def _get_context_lines(self, lines: List[str], start: int, end: int, 
                          context_before: int = 3, context_after: int = 3) -> str:
        """Get code with surrounding context"""
        context_start = max(0, start - 1 - context_before)
        context_end = min(len(lines), end + context_after)
        
        context_lines = []
        for i in range(context_start, context_end):
            prefix = "    " if i < start - 1 or i >= end else ""
            context_lines.append(f"{prefix}{lines[i]}")
        
        return '\n'.join(context_lines)
    
    def _create_function_chunk(self, node: ast.FunctionDef, lines: List[str], 
                             file_path: str, imports: List[str], tree: ast.AST) -> CodeChunk:
        """Create chunk for a function with enhanced context"""
        start_line = node.lineno
        end_line = node.end_lineno or start_line
        
        # Get function content WITH context
        content = self._get_context_lines(lines, start_line, end_line)
        
        # Extract function calls
        function_calls = self._extract_function_calls(node)
        
        # Calculate complexity
        complexity = self._calculate_complexity(node)
        
        # Add docstring and type hints context
        docstring = ast.get_docstring(node) or ""
        
        # Create enriched content with context
        enriched_content = f"# File: {file_path}\n"
        enriched_content += f"# Function: {node.name}\n"
        enriched_content += f"# Lines: {start_line}-{end_line}\n"
        enriched_content += f"# Complexity: {complexity}\n"
        if imports:
            enriched_content += "# Relevant imports:\n" + '\n'.join(f"# {imp}" for imp in imports[:5]) + "\n"
        if function_calls:
            enriched_content += f"# Calls: {', '.join(function_calls[:10])}\n"
        enriched_content += f"\n{content}"
        
        return CodeChunk(
            content=enriched_content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            function_name=node.name,
            class_name="",
            chunk_type="function",
            imports=imports,
            calls=function_calls,
            complexity=complexity,
            metadata={
                "docstring": docstring,
                "args": [arg.arg for arg in node.args.args],
                "returns": ast.unparse(node.returns) if node.returns else None,
                "is_async": isinstance(node, ast.AsyncFunctionDef),
                "decorators": [ast.unparse(dec) for dec in node.decorator_list]
            }
        )
    
    def _create_class_chunk(self, node: ast.ClassDef, lines: List[str], 
                          file_path: str, imports: List[str]) -> CodeChunk:
        """Create chunk for a class with enhanced metadata"""
        start_line = node.lineno
        end_line = node.end_lineno or start_line
        
        # Get class content with context
        content = self._get_context_lines(lines, start_line, end_line)
        
        docstring = ast.get_docstring(node) or ""
        methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
        
        # Calculate total complexity of class
        total_complexity = sum(
            self._calculate_complexity(n) 
            for n in node.body 
            if isinstance(n, ast.FunctionDef)
        )
        
        enriched_content = f"# File: {file_path}\n"
        enriched_content += f"# Class: {node.name}\n"
        enriched_content += f"# Lines: {start_line}-{end_line}\n"
        enriched_content += f"# Methods: {len(methods)}\n"
        enriched_content += f"# Total Complexity: {total_complexity}\n"
        if imports:
            enriched_content += "# Relevant imports:\n" + '\n'.join(f"# {imp}" for imp in imports[:5]) + "\n"
        enriched_content += f"\n{content}"
        
        return CodeChunk(
            content=enriched_content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            function_name="",
            class_name=node.name,
            chunk_type="class",
            imports=imports,
            complexity=total_complexity,
            metadata={
                "docstring": docstring,
                "methods": methods,
                "bases": [ast.unparse(base) for base in node.bases],
                "decorators": [ast.unparse(dec) for dec in node.decorator_list]
            }
        )
    
    def _create_module_chunk(self, content: str, file_path: str, imports: List[str]) -> CodeChunk:
        """Create a chunk for module-level code and overview"""
        lines = content.split('\n')
        
        # Extract module docstring if exists
        try:
            tree = ast.parse(content)
            module_docstring = ast.get_docstring(tree) or ""
        except:
            module_docstring = ""
        
        # Count different elements
        try:
            tree = ast.parse(content)
            num_functions = len([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)])
            num_classes = len([n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)])
        except:
            num_functions = 0
            num_classes = 0
        
        # Create module overview
        overview = f"# File: {file_path}\n"
        overview += f"# Module Overview\n"
        overview += f"# Functions: {num_functions}, Classes: {num_classes}\n"
        if module_docstring:
            overview += f'"""{module_docstring}"""\n'
        if imports:
            overview += "\n# Imports:\n" + '\n'.join(imports) + "\n"
        
        # Add first 30 lines for context
        overview += "\n# Module content preview:\n"
        overview += '\n'.join(lines[:30])
        if len(lines) > 30:
            overview += f"\n# ... ({len(lines)-30} more lines)"
        
        return CodeChunk(
            content=overview,
            file_path=file_path,
            start_line=1,
            end_line=len(lines),
            function_name="",
            class_name="",
            chunk_type="module",
            imports=imports,
            metadata={
                "module_docstring": module_docstring,
                "total_lines": len(lines),
                "num_functions": num_functions,
                "num_classes": num_classes
            }
        )
    
    def _build_relationships(self, chunks: List[CodeChunk]):
        """Build call graph and relationships between chunks"""
        # Build reverse call graph
        for chunk in chunks:
            if chunk.chunk_type == "function":
                for called_func in chunk.calls:
                    if called_func in self.function_map:
                        target_chunk = self.function_map[called_func]
                        if chunk.function_name not in target_chunk.called_by:
                            target_chunk.called_by.append(chunk.function_name)
        
        # Extract external dependencies
        for chunk in chunks:
            external_deps = []
            for imp in chunk.imports:
                if imp.startswith('import '):
                    pkg = imp.split()[1].split('.')[0]
                    external_deps.append(pkg)
                elif imp.startswith('from '):
                    pkg = imp.split()[1].split('.')[0]
                    external_deps.append(pkg)
            chunk.dependencies = list(set(external_deps))
        
        print(f"✓ Built relationships for {len(chunks)} chunks")
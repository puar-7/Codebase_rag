from openai import OpenAI #SDK client
from typing import List, Tuple, Dict
from config import Config
from code_parser import CodeChunk
import json

class LLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=Config.OPENAI_API_KEY,
        ) #Creates an SDK client but overrides the base URL to OpenRouter.
        self.model = Config.LLM_MODEL
        self.conversation_history = []  #Track conversation for follow-ups
    
    def generate_answer(self, query: str, relevant_chunks: List[Tuple[CodeChunk, float]],
                   include_relationships: bool = True) -> str:
        """Generate answer using retrieved code chunks with enhanced context"""
        query_type = self._detect_query_type(query)#detects the type of query to customize prompting (explanation, debugging, improvement, etc.)
        context = self._prepare_context(relevant_chunks, include_relationships)# format all the retrieved code into a clean string.
        prompt = self._create_prompt(query, context, query_type)#builds the user message prompt with instructions based on query type

        try:
            #This is the actual API call. It sends the request to the LLM service
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt(query_type)},#behavior instructions tuned by query type
                    {"role": "user", "content": prompt}
                ],
                max_tokens=Config.MAX_TOKENS,
                temperature=0.1
            )

            # --- robust extraction across providers/schemas ---
            content = None
#choices = list of possible completions returned by the LLM
            # 1) OpenAI-style object (preferred)
            if hasattr(resp, "choices") and resp.choices:#
                choice0 = resp.choices[0]
                # chat vs text completion
                #Does choices[0] include a non-empty message, and does that message include a non-empty content field?
                if hasattr(choice0, "message") and choice0.message and getattr(choice0.message, "content", None):
                    content = choice0.message.content
                elif hasattr(choice0, "text") and choice0.text:
                    content = choice0.text

            # 2) Dict-like fallback (response might be raw dict)
            if content is None and isinstance(resp, dict):
                ch = (resp.get("choices") or [])
                if ch:
                    msg = ch[0].get("message") or {}
                    content = msg.get("content") or ch[0].get("text")

            # 3) Last resort: stringify
            if content is None:
                return f"❌ Error generating response: unexpected LLM payload: {str(resp)[:300]}"

            # Store conversation (Appends the Q/A to short conversation buffer)
            self.conversation_history.append({
                "query": query,
                "answer": content,
                "chunks": [chunk.function_name or chunk.class_name for chunk, _ in relevant_chunks]
            })
            return content

        except Exception as e:
            return f"❌ Error generating response: {e}"

    
    def _detect_query_type(self, query: str) -> str:
        """Detect the type of query to customize prompting"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['how', 'how does', 'how do', 'explain']):
            return 'explanation'
        elif any(word in query_lower for word in ['what is', 'what does', 'what are']):
            return 'definition'
        elif any(word in query_lower for word in ['where', 'which file', 'which function']):
            return 'location'
        elif any(word in query_lower for word in ['why', 'reason']):
            return 'reasoning'
        elif any(word in query_lower for word in ['find', 'search', 'show me']):
            return 'search'
        elif any(word in query_lower for word in ['bug', 'issue', 'problem', 'error', 'wrong']):
            return 'debugging'
        elif any(word in query_lower for word in ['improve', 'optimize', 'refactor', 'better']):
            return 'improvement'
        elif any(word in query_lower for word in ['test', 'testing']):
            return 'testing'
        else:
            return 'general'
    
    def _prepare_context(self, relevant_chunks: List[Tuple[CodeChunk, float]], 
                        include_relationships: bool = True) -> str:
        """Prepare enhanced context from retrieved chunks"""
        context = "=" * 80 + "\n"
        context += "RELEVANT CODE SECTIONS\n"
        context += "=" * 80 + "\n\n"
        
        for i, (chunk, score) in enumerate(relevant_chunks, 1):
            context += f"{'─' * 80}\n"
            context += f"📍 SECTION {i} (Relevance: {score:.3f})\n"
            context += f"{'─' * 80}\n"
            context += f"📁 File: {chunk.file_path}\n"
            context += f"📏 Lines: {chunk.start_line}-{chunk.end_line}\n"
            context += f"🏷️  Type: {chunk.chunk_type}\n"
            
            if chunk.function_name:
                context += f"⚙️  Function: {chunk.function_name}\n"
            if chunk.class_name:
                context += f"📦 Class: {chunk.class_name}\n"
            
            # Add complexity info
            if chunk.complexity > 0:
                complexity_label = "🔴 High" if chunk.complexity > 10 else "🟡 Medium" if chunk.complexity > 5 else "🟢 Low"
                context += f"🔢 Complexity: {chunk.complexity} ({complexity_label})\n"
            
            # Add relationship information
            if include_relationships:
                if chunk.calls:
                    context += f"📞 Calls: {', '.join(chunk.calls[:5])}\n" #string listing the first up to 5 function names
                    if len(chunk.calls) > 5: #if more than 5 functions are called, indicate how many more
                        context += f"   ... and {len(chunk.calls) - 5} more\n"
                
                if chunk.called_by:
                    context += f"📲 Called by: {', '.join(chunk.called_by[:5])}\n"
                    if len(chunk.called_by) > 5:
                        context += f"   ... and {len(chunk.called_by) - 5} more\n"
                
                if chunk.dependencies:
                    context += f"📚 Dependencies: {', '.join(chunk.dependencies[:5])}\n"
            
            # Add metadata
            if chunk.metadata.get('docstring'):
                context += f"\n📝 Docstring:\n{chunk.metadata['docstring'][:200]}\n"
            
            context += f"\n💻 Code:\n{chunk.content}\n\n"
        
        return context
    
    def _create_prompt(self, query: str, context: str, query_type: str) -> str:
        """Create enhanced prompt based on query type"""
        
        base_prompt = f"""Based on the provided code sections, please answer the following question:

🔍 QUESTION: {query}

{context}"""
        
        # Customize instructions based on query type
        if query_type == 'explanation':
            instructions = """
Please provide a comprehensive explanation that:
1. Explains HOW the code works step-by-step
2. References specific functions, classes, and line numbers
3. Describes the flow of execution and key logic
4. Points out important patterns or techniques used
5. Mentions any edge cases or special handling
"""
        
        elif query_type == 'debugging':
            instructions = """
Please provide a debugging analysis that:
1. Identifies potential issues or bugs in the code
2. Explains WHY these might be problems
3. References specific line numbers where issues occur
4. Suggests fixes or improvements
5. Points out any error handling gaps
"""
        
        elif query_type == 'improvement':
            instructions = """
Please provide improvement suggestions that:
1. Identifies areas for optimization or refactoring
2. Explains WHY these improvements would help
3. References specific code sections that need changes
4. Suggests concrete improvements
5. Considers performance, readability, and maintainability
"""
        
        elif query_type == 'location':
            instructions = """
Please provide a clear answer that:
1. Identifies the EXACT file and line numbers
2. Shows the relevant code snippet
3. Explains the context around this location
4. Mentions related code if relevant
"""
        
        elif query_type == 'testing':
            instructions = """
Please provide testing guidance that:
1. Suggests what should be tested
2. Identifies edge cases and test scenarios
3. Points to specific functions/classes to test
4. Suggests testing approaches (unit, integration, etc.)
"""
        
        else:  # general
            instructions = """
Please provide a comprehensive answer that:
1. Directly answers the question
2. References specific files, functions, and line numbers
3. Explains the code functionality clearly
4. Points to the exact code sections that support your answer
5. Highlights any important patterns or relationships
"""
        
        return base_prompt + instructions + """
If you cannot find relevant information in the provided code sections, please state that clearly.
Be precise, specific, and always ground your answers in the actual code provided.
"""
    
    def _get_system_prompt(self, query_type: str) -> str:
        """Get enhanced system prompt based on query type"""
        
        base_prompt = """You are an expert code analyst and software engineer helping developers understand codebases.

Your core responsibilities:
- Analyze code sections and provide clear, accurate explanations
- Answer questions about code functionality, structure, and relationships
- Always reference specific files and line numbers when making claims
- Explain complex code concepts in simple, understandable terms
- Point out important patterns, potential issues, or best practices when relevant
- Be precise and always ground your answers in the actual code provided

Your responses should be:
- Detailed but concise
- Technically accurate
- Well-structured and easy to follow
- Supported by specific code references
"""
        
        # Add query-specific guidance
        if query_type == 'debugging':
            base_prompt += """
Focus on identifying issues, bugs, and potential problems. Be thorough in your analysis.
"""
        elif query_type == 'improvement':
            base_prompt += """
Focus on optimization opportunities, code quality, and best practices. Be constructive and specific.
"""
        elif query_type == 'explanation':
            base_prompt += """
Focus on clarity and thoroughness. Break down complex logic into understandable steps.
"""
        
        return base_prompt
    
    def generate_summary(self, chunks: List[CodeChunk], focus: str = "general") -> str:
        """Generate a summary of the codebase or specific aspect"""
        
        # Prepare summary context
        summary_context = self._prepare_summary_context(chunks, focus)
        
        prompt = f"""Please provide a comprehensive summary of this codebase focusing on: {focus}

{summary_context}

Provide a structured summary that includes:
1. Overview of the codebase purpose and structure
2. Key components and their relationships
3. Important patterns and architectural decisions
4. Notable complexity or potential issues
5. External dependencies

Keep the summary concise but informative."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt("general")},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000,
                temperature=0.2
            )
            
            content = None
            if hasattr(resp, "choices") and resp.choices:
                ch0 = resp.choices[0]
                if hasattr(ch0, "message") and ch0.message and getattr(ch0.message, "content", None):
                    content = ch0.message.content
                elif hasattr(ch0, "text") and ch0.text:
                    content = ch0.text
            elif isinstance(resp, dict):
                ch = (resp.get("choices") or [])
                if ch:
                    msg = ch[0].get("message") or {}
                    content = msg.get("content") or ch[0].get("text")

            if content is None:
                return f"❌ Error generating summary: unexpected LLM payload: {str(resp)[:300]}"

            return content
            
        except Exception as e:
            return f"❌ Error generating summary: {e}"
    
    def _prepare_summary_context(self, chunks: List[CodeChunk], focus: str) -> str:
        """Prepare context for codebase summary"""
        context = "CODEBASE OVERVIEW:\n\n"
        
        # Group by file
        files = {}
        for chunk in chunks:
            if chunk.file_path not in files:
                files[chunk.file_path] = []
            files[chunk.file_path].append(chunk)
        
        context += f"📊 Statistics:\n"
        context += f"   Total Files: {len(files)}\n"
        context += f"   Total Chunks: {len(chunks)}\n"
        context += f"   Functions: {len([c for c in chunks if c.chunk_type == 'function'])}\n"
        context += f"   Classes: {len([c for c in chunks if c.chunk_type == 'class'])}\n\n"
        
        # Add high-level structure
        context += "📁 File Structure:\n"
        for file_path, file_chunks in list(files.items())[:10]:  # Top 10 files
            context += f"\n{file_path}:\n"
            for chunk in file_chunks[:5]:  # Top 5 chunks per file
                if chunk.function_name:
                    context += f"  - Function: {chunk.function_name}\n"
                elif chunk.class_name:
                    context += f"  - Class: {chunk.class_name}\n"
        
        # Add complexity info
        high_complexity = [c for c in chunks if c.complexity > 10]
        if high_complexity:
            context += f"\n⚠️  High Complexity Functions ({len(high_complexity)}):\n"
            for chunk in high_complexity[:5]:
                context += f"  - {chunk.function_name} (complexity: {chunk.complexity})\n"
        
        # Add dependencies
        all_deps = set(dep for chunk in chunks for dep in chunk.dependencies)
        if all_deps:
            context += f"\n📚 External Dependencies:\n"
            context += f"   {', '.join(sorted(list(all_deps)[:15]))}\n"
        
        return context
    
    def get_conversation_context(self) -> str:
        """Get recent conversation history for context"""
        if not self.conversation_history:
            return ""
        
        context = "Recent conversation:\n"
        for entry in self.conversation_history[-3:]:  # Last 3 exchanges
            context += f"Q: {entry['query']}\n"
            context += f"A: {entry['answer'][:200]}...\n\n"
        
        return context
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
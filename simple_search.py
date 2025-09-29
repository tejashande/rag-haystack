"""
Simple Search-based RAG System
A more straightforward implementation for testing.
"""

import os
import re
from typing import List, Dict, Any


class SimpleSearchRAG:
    """
    A simple search-based RAG system.
    """
    
    def __init__(self, document_dir: str = "documents"):
        """Initialize the RAG system."""
        self.document_dir = document_dir
        self.documents = []
        self.load_documents()
    
    def load_documents(self):
        """Load documents from the document directory."""
        if not os.path.exists(self.document_dir):
            print(f"❌ Document directory '{self.document_dir}' not found!")
            return
        
        print("📚 Loading documents...")
        for filename in os.listdir(self.document_dir):
            if filename.endswith('.txt'):
                file_path = os.path.join(self.document_dir, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as file:
                        content = file.read()
                        self.documents.append({
                            'content': content,
                            'filename': filename,
                            'path': file_path
                        })
                        print(f"✓ Loaded: {filename}")
                except Exception as e:
                    print(f"✗ Error loading {filename}: {e}")
        
        print(f"✅ Successfully loaded {len(self.documents)} documents!")
    
    def simple_search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Simple keyword-based search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        if not self.documents:
            return []
        
        query_words = self.tokenize(query.lower())
        scored_docs = []
        
        for doc in self.documents:
            content_lower = doc['content'].lower()
            score = 0
            
            # Count word matches
            for word in query_words:
                score += content_lower.count(word)
            
            if score > 0:
                scored_docs.append({
                    'document': doc,
                    'score': score
                })
        
        # Sort by score and return top_k
        scored_docs.sort(key=lambda x: x['score'], reverse=True)
        return scored_docs[:top_k]
    
    def tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return re.findall(r'\b\w+\b', text.lower())
    
    def ask_question(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Ask a question and get an answer.
        
        Args:
            question: The question to ask
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary containing the answer and relevant documents
        """
        print(f"\n❓ Question: {question}")
        print("-" * 60)
        
        # Search for relevant documents
        relevant_docs = self.simple_search(question, top_k)
        
        if not relevant_docs:
            answer = "I couldn't find any relevant information to answer your question."
            sources = []
        else:
            # Generate simple answer
            context_parts = []
            sources = []
            
            for doc_info in relevant_docs:
                doc = doc_info['document']
                context_parts.append(f"From {doc['filename']}:\n{doc['content'][:300]}...")
                sources.append(doc['filename'])
            
            context = "\n\n".join(context_parts)
            answer = f"Based on the available information:\n\n{context}"
        
        print(f"🤖 Answer: {answer}")
        if sources:
            print(f"📚 Sources: {', '.join(sources)}")
        else:
            print("❌ No relevant sources found")
        
        return {
            'answer': answer,
            'documents': relevant_docs,
            'sources': sources
        }


def main():
    """Main function to demonstrate the RAG system."""
    print("🤖 Simple Search RAG System")
    print("=" * 50)
    
    # Initialize RAG system
    rag = SimpleSearchRAG(document_dir="documents")
    
    if not rag.documents:
        print("❌ No documents loaded. Please check your documents directory.")
        return
    
    # Test questions
    questions = [
        "artificial intelligence",
        "machine learning",
        "neural networks", 
        "deep learning",
        "computer vision",
        "natural language processing"
    ]
    
    print("\n" + "="*60)
    print("TESTING SEARCH")
    print("="*60)
    
    for question in questions:
        result = rag.ask_question(question)
        print("\n" + "="*60)


if __name__ == "__main__":
    main()

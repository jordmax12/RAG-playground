#!/usr/bin/env python3
"""
Simple RAG (Retrieval-Augmented Generation) System
This demonstrates how to build a basic RAG system from scratch.
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Tuple
import glob

# Load environment variables
load_dotenv('config.env')

class SimpleRAG:
    def __init__(self, documents_folder: str = "documents"):
        """Initialize the RAG system."""
        self.documents_folder = documents_folder
        self.documents = []
        self.chunks = []
        self.embeddings = None
        self.index = None
        
        # Initialize the embedding model (runs locally, no API key needed)
        print("🔄 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded!")
        
        # Initialize OpenAI client
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key or api_key == 'your_openai_api_key_here':
            print("⚠️  OpenAI API key not set. You can still test the retrieval part!")
            self.openai_client = None
        else:
            self.openai_client = OpenAI(api_key=api_key)
            print("✅ OpenAI client initialized!")
    
    def load_documents(self):
        """Load all text documents from the documents folder."""
        print(f"📂 Loading documents from {self.documents_folder}/...")
        
        # Find all .txt files
        txt_files = glob.glob(f"{self.documents_folder}/*.txt")
        
        if not txt_files:
            print("❌ No .txt files found in documents folder!")
            return
        
        for file_path in txt_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
                    filename = os.path.basename(file_path)
                    self.documents.append({
                        'filename': filename,
                        'content': content
                    })
                    print(f"   📄 Loaded: {filename}")
            except Exception as e:
                print(f"   ❌ Error loading {file_path}: {e}")
        
        print(f"✅ Loaded {len(self.documents)} documents!")
    
    def chunk_documents(self, chunk_size: int = 500):
        """Split documents into smaller chunks for better retrieval."""
        print("✂️  Chunking documents...")
        
        for doc in self.documents:
            content = doc['content']
            filename = doc['filename']
            
            # Simple chunking by splitting on double newlines (paragraphs)
            paragraphs = content.split('\n\n')
            
            current_chunk = ""
            for paragraph in paragraphs:
                # If adding this paragraph would exceed chunk_size, save current chunk
                if len(current_chunk) + len(paragraph) > chunk_size and current_chunk:
                    self.chunks.append({
                        'text': current_chunk.strip(),
                        'source': filename
                    })
                    current_chunk = paragraph
                else:
                    current_chunk += "\n\n" + paragraph if current_chunk else paragraph
            
            # Don't forget the last chunk
            if current_chunk.strip():
                self.chunks.append({
                    'text': current_chunk.strip(),
                    'source': filename
                })
        
        print(f"✅ Created {len(self.chunks)} chunks!")
    
    def create_embeddings(self):
        """Create embeddings for all chunks."""
        print("🧮 Creating embeddings...")
        
        if not self.chunks:
            print("❌ No chunks to embed! Load documents first.")
            return
        
        # Extract text from chunks
        texts = [chunk['text'] for chunk in self.chunks]
        
        # Create embeddings
        self.embeddings = self.embedding_model.encode(texts)
        print(f"✅ Created embeddings with shape: {self.embeddings.shape}")
    
    def build_index(self):
        """Build FAISS index for fast similarity search."""
        print("🔍 Building search index...")
        
        if self.embeddings is None:
            print("❌ No embeddings found! Create embeddings first.")
            return
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        
        # Add embeddings to index
        self.index.add(self.embeddings.astype('float32'))
        
        print(f"✅ Index built with {self.index.ntotal} vectors!")
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        """Search for relevant chunks given a query."""
        if self.index is None:
            print("❌ No search index found! Build index first.")
            return []
        
        # Encode the query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Return results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            chunk = self.chunks[idx]
            results.append((chunk['text'], chunk['source'], float(score)))
        
        return results
    
    def generate_answer(self, query: str, context_chunks: List[str]) -> str:
        """Generate an answer using OpenAI given the query and context."""
        if not self.openai_client:
            return "❌ OpenAI API key not configured. Cannot generate answers."
        
        # Combine context chunks
        context = "\n\n".join(context_chunks)
        
        # Create prompt
        prompt = f"""Based on the following information, please answer the question.

Context:
{context}

Question: {query}

Please provide a clear and concise answer based only on the information provided in the context. If the answer cannot be found in the context, please say so."""

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"❌ Error generating answer: {e}"
    
    def ask(self, query: str, top_k: int = 3) -> str:
        """Ask a question and get an answer using RAG."""
        print(f"\n🤔 Question: {query}")
        print("=" * 50)
        
        # Step 1: Retrieve relevant chunks
        results = self.search(query, top_k)
        
        if not results:
            return "❌ No relevant information found."
        
        # Step 2: Show retrieved chunks
        print("📚 Retrieved information:")
        context_chunks = []
        for i, (text, source, score) in enumerate(results, 1):
            print(f"\n   {i}. From {source} (similarity: {score:.3f}):")
            print(f"      {text[:200]}{'...' if len(text) > 200 else ''}")
            context_chunks.append(text)
        
        # Step 3: Generate answer
        print("\n🤖 Generating answer...")
        answer = self.generate_answer(query, context_chunks)
        
        print("\n💡 Answer:")
        print(answer)
        print("=" * 50)
        
        return answer

def main():
    """Main function to demonstrate the RAG system."""
    print("🚀 Simple RAG System Demo")
    print("=" * 50)
    
    # Initialize RAG system
    rag = SimpleRAG()
    
    # Build the knowledge base
    rag.load_documents()
    rag.chunk_documents()
    rag.create_embeddings()
    rag.build_index()
    
    print("\n✅ RAG system ready!")
    print("\nYou can now ask questions about:")
    print("- Coffee brewing and preparation")
    print("- Python programming basics") 
    print("- Space facts and exploration")
    
    # Example queries
    example_queries = [
        "How do I brew coffee with a French press?",
        "What are Python data types?",
        "How big is Jupiter compared to other planets?",
        "What is the best way to store coffee beans?",
        "How do I write a function in Python?"
    ]
    
    print(f"\n📝 Try asking questions like:")
    for query in example_queries:
        print(f"   - {query}")
    
    # Interactive mode
    print(f"\n" + "=" * 50)
    print("💬 Interactive Mode (type 'quit' to exit)")
    print("=" * 50)
    
    while True:
        try:
            user_query = input("\n❓ Your question: ").strip()
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            if user_query:
                rag.ask(user_query)
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()

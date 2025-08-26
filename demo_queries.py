#!/usr/bin/env python3
"""
Demo script to show RAG system capabilities
"""

from simple_rag import SimpleRAG

def demo_rag():
    print("🚀 RAG System Demo - Automated Queries")
    print("=" * 60)
    
    # Initialize and build RAG system
    rag = SimpleRAG()
    rag.load_documents()
    rag.chunk_documents()
    rag.create_embeddings()
    rag.build_index()
    
    # Demo queries
    queries = [
        "How do I brew coffee with a French press?",
        "What are Python data types?", 
        "How big is Jupiter?",
        "What is the best way to store coffee beans?",
        "How do I write a function in Python?",
        "What is the nearest star to Earth?",
        "How do you make cold brew coffee?",
        "What are Python libraries used for data analysis?"
    ]
    
    print(f"\n🎯 Testing {len(queries)} queries...\n")
    
    for i, query in enumerate(queries, 1):
        print(f"Query {i}/{len(queries)}")
        rag.ask(query)
        print("\n" + "-" * 60 + "\n")

if __name__ == "__main__":
    demo_rag()

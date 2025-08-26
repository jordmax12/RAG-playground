# Simple RAG System 🤖📚

A complete **Retrieval-Augmented Generation (RAG)** system built from scratch in Python. This project demonstrates how to build an AI system that can answer questions about your own documents.

## 🎯 What is RAG?

**RAG (Retrieval-Augmented Generation)** combines two AI techniques:
1. **Retrieval**: Finding relevant information from your documents
2. **Generation**: Using an LLM to generate answers based on that information

**Why RAG?** LLMs have knowledge cutoffs and can't know about your specific documents. RAG lets you "teach" the LLM about your data without retraining.

## 🚀 Quick Start

### Prerequisites

- Python 3.9+ (tested with Python 3.12)
- OpenAI API key (optional - system works without it for retrieval testing)

### 1. Clone and Setup

```bash
git clone <your-repo>
cd RAG-playground

# Create virtual environment
python3 -m venv rag_env
source rag_env/bin/activate  # On Windows: rag_env\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install openai python-dotenv sentence-transformers faiss-cpu "numpy<2"
```

### 2. Configure API Key (Optional)

```bash
# Copy the config template
cp sample.config.env config.env

# Edit config.env and add your OpenAI API key
# Get one from: https://platform.openai.com/api-keys
```

### 3. Add Your Documents

```bash
# Add any .txt files to the documents/ folder
echo "Your content here" > documents/my_notes.txt
```

The system comes with sample documents about:
- ☕ Coffee brewing and preparation
- 🐍 Python programming basics
- 🚀 Space facts and exploration

### 4. Run the System

```bash
# Interactive mode
python simple_rag.py

# Demo with pre-defined queries
python demo_queries.py
```

## 📁 Project Structure

```
RAG-playground/
├── README.md                 # This file
├── simple_rag.py            # Main RAG system
├── demo_queries.py          # Demo script with example queries
├── config.env               # Configuration file
├── sample.config.env        # Config template
├── documents/               # Your knowledge base
│   ├── coffee_guide.txt
│   ├── python_basics.txt
│   └── space_facts.txt
├── rag_env/                 # Virtual environment
└── .gitignore
```

## 🧪 Testing Instructions

### Test 1: Basic Functionality (No API Key Required)

```bash
source rag_env/bin/activate
python simple_rag.py
```

**What to expect:**
- ✅ Documents loaded successfully
- ✅ Embeddings created
- ✅ Search index built
- ✅ Retrieval working (shows relevant chunks)
- ⚠️ Answer generation disabled (no API key)

**Try these queries:**
- "How do I brew coffee with a French press?"
- "What are Python data types?"
- "How big is Jupiter?"

### Test 2: Full RAG with Answer Generation (API Key Required)

1. Add your OpenAI API key to `config.env`
2. Run the system:

```bash
source rag_env/bin/activate
python simple_rag.py
```

**What to expect:**
- ✅ Everything from Test 1
- ✅ AI-generated answers based on your documents

### Test 3: Automated Demo

```bash
source rag_env/bin/activate
python demo_queries.py
```

Runs 8 pre-defined queries to demonstrate the system capabilities.

### Test 4: Add Your Own Documents

```bash
# Create a new document
cat > documents/my_expertise.txt << EOF
Machine Learning Basics

Neural networks are computational models inspired by biological neural networks.
They consist of layers of interconnected nodes (neurons) that process information.

Key components:
- Input layer: Receives data
- Hidden layers: Process information
- Output layer: Produces results

Training involves adjusting weights based on error feedback.
EOF

# Test with your new document
python simple_rag.py
# Ask: "What are neural networks?"
```

## 🔧 How It Works

### 1. Document Processing
```python
# Load documents from documents/ folder
rag.load_documents()

# Split into chunks for better retrieval
rag.chunk_documents()
```

### 2. Create Embeddings
```python
# Convert text to numerical vectors
rag.create_embeddings()

# Build search index for fast similarity search
rag.build_index()
```

### 3. Query Processing
```python
# For each query:
# 1. Find most relevant chunks
results = rag.search(query, top_k=3)

# 2. Generate answer using retrieved context
answer = rag.generate_answer(query, context_chunks)
```

## 📊 System Architecture

```
Your Question
     ↓
[Embedding Model] → Query Vector
     ↓
[Vector Search] → Find Similar Chunks
     ↓
[Retrieved Context] + [Your Question]
     ↓
[OpenAI GPT] → Generated Answer
```

## 🛠️ Customization

### Change Embedding Model
```python
# In simple_rag.py, line 35
self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Try other models:
# 'all-mpnet-base-v2'  # Better quality, slower
# 'all-distilroberta-v1'  # Good balance
```

### Adjust Chunk Size
```python
# In simple_rag.py, when calling chunk_documents()
rag.chunk_documents(chunk_size=300)  # Smaller chunks
rag.chunk_documents(chunk_size=800)  # Larger chunks
```

### Change Number of Retrieved Chunks
```python
# When asking questions
rag.ask(query, top_k=5)  # Retrieve top 5 chunks instead of 3
```

## 🐛 Troubleshooting

### Common Issues

**1. NumPy Version Error**
```bash
pip install "numpy<2"
```

**2. OpenAI API Error**
- Check your API key in `config.env`
- Ensure you have credits in your OpenAI account
- Verify the key format (starts with `sk-`)

**3. No Documents Found**
- Ensure `.txt` files are in the `documents/` folder
- Check file permissions

**4. Poor Retrieval Results**
- Try different chunk sizes
- Add more relevant documents
- Use more specific queries

### Debug Mode

Add debug prints to see what's happening:

```python
# In simple_rag.py, add after line 150:
print(f"DEBUG: Query embedding shape: {query_embedding.shape}")
print(f"DEBUG: Search results: {len(results)} chunks found")
```

## 📈 Performance Tips

1. **Document Quality**: Clean, well-structured documents work better
2. **Chunk Size**: 200-600 characters usually work best
3. **Query Specificity**: Specific questions get better results
4. **Document Variety**: Include diverse content for broader knowledge

## 🔮 Next Steps

Want to enhance your RAG system? Try:

- **Web Interface**: Add a Flask/Streamlit frontend
- **Multiple File Types**: Support PDF, DOCX, etc.
- **Better Chunking**: Use semantic chunking instead of paragraph-based
- **Conversation Memory**: Add chat history
- **Source Citations**: Show exactly which document answered the question
- **Hybrid Search**: Combine vector search with keyword search

## 📝 Example Queries

### Coffee Questions
- "How do I make cold brew coffee?"
- "What's the difference between light and dark roast?"
- "How should I store coffee beans?"

### Python Questions  
- "What are Python data types?"
- "How do I write a function in Python?"
- "What libraries are used for data analysis?"

### Space Questions
- "How big is Jupiter compared to other planets?"
- "What is the nearest star to Earth?"
- "When was the first moon landing?"

## 🤝 Contributing

1. Fork the repository
2. Add new features or fix bugs
3. Test thoroughly
4. Submit a pull request

## 📄 License

MIT License - feel free to use this for learning and projects!

## 🆘 Support

Having issues? Check:
1. This README's troubleshooting section
2. The error messages (they're usually helpful!)
3. Your Python and package versions

---

**Happy RAG-ing!** 🚀 You now have a complete understanding of how modern AI systems work with documents!

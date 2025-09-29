# RAG System with Haystack

A comprehensive Retrieval-Augmented Generation (RAG) system with multiple implementations, designed to work without paid subscriptions or external API costs.

## 🎯 Two Implementation Options

### Option 1: Simple RAG (No Dependencies)
- **Files**: `simple_search.py`, `interactive_test.py`
- **Dependencies**: Python standard library only
- **Perfect for**: Quick demos, learning RAG concepts

### Option 2: Haystack RAG (Full Features)
- **Files**: `haystack_demo.py`, `haystack_interactive_demo.py`
- **Dependencies**: Haystack, transformers, torch
- **Perfect for**: Production use, advanced features

## Features

- **Free and Open Source**: Uses only free, open-source components
- **Multiple Implementations**: Simple and Haystack versions
- **Easy Setup**: Choose your complexity level
- **Interactive Interface**: Command-line interface for asking questions
- **Document Indexing**: Automatically indexes text documents from a directory

## Project Structure

```
haystack_learning/
├── documents/                    # Sample documents for indexing
│   ├── ai_basics.txt
│   ├── machine_learning.txt
│   └── deep_learning.txt
├── simple_search.py             # Simple RAG implementation (no deps)
├── interactive_test.py          # Interactive simple version
├── haystack_demo.py             # Haystack-style RAG demo
├── haystack_interactive_demo.py # Interactive Haystack version
├── requirements.txt             # Full Haystack dependencies
├── requirements_simple.txt      # No dependencies needed
└── README.md                    # This file
```

## Setup Instructions

### Option 1: Simple RAG (No Dependencies)
```bash
# No setup needed - just run!
python simple_search.py
python interactive_test.py
```

### Option 2: Haystack RAG (Full Features)
```bash
# Install dependencies
pip install -r requirements.txt

# Run Haystack demos
python haystack_demo.py
python haystack_interactive_demo.py
```

## How It Works

1. **Document Loading**: The system loads all `.txt` files from the `documents/` directory
2. **Indexing**: Documents are stored in memory for fast access
3. **Retrieval**: When you ask a question, the system searches for relevant documents using keyword matching
4. **Answer Generation**: A simple answer is generated based on the retrieved context

## Adding Your Own Documents

1. Add `.txt` files to the `documents/` directory
2. The system will automatically index them when you run it
3. Ask questions about the content in your documents

## Example Questions

- "artificial intelligence"
- "machine learning"
- "neural networks"
- "deep learning"
- "computer vision"
- "natural language processing"

## Technical Details

- **Document Store**: In-memory storage (fast access)
- **Retriever**: Keyword-based search
- **No External APIs**: Everything runs locally
- **No Dependencies**: Uses only Python standard library

## Limitations

- This is a basic implementation for learning purposes
- Answer generation is simple (no LLM integration)
- Documents are stored in memory (not persistent)
- Uses keyword matching (not semantic search)

## Next Steps for Enhancement

1. **Add Embeddings**: Integrate sentence-transformers for semantic search
2. **LLM Integration**: Connect to a local LLM or API for better answer generation
3. **Persistent Storage**: Use a database for document storage
4. **Web Interface**: Create a web UI for the RAG system
5. **Advanced Retrieval**: Implement hybrid search (keywords + embeddings)

## Troubleshooting

### Common Issues

1. **No Documents Found**: Check that the `documents/` directory exists and contains `.txt` files
2. **Memory Issues**: For large documents, consider chunking them into smaller pieces

### Getting Help

If you encounter issues:
1. Check that your documents are in the correct format
2. Make sure the `documents/` directory exists
3. Verify that your documents contain the keywords you're searching for

## License

This project is open source and free to use for educational purposes.

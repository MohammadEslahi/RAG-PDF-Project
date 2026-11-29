# PDF Question Answering System (RAG)

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about PDF documents and receive AI-generated answers based on the document's content.

This project demonstrates a basic RAG pipeline, combining document processing, text embeddings, vector search, and a Large Language Model (LLM).

## Features

- **PDF Text Extraction:** Extracts text from PDF documents using PyPDF.
- **Text Chunking:** Splits extracted text into smaller chunks using LangChain.
- **Embedding Generation:** Converts text chunks into numerical vectors using HuggingFace sentence-transformers.
- **Vector Database:** Stores embeddings and document metadata using ChromaDB.
- **Semantic Search:** Retrieves the most relevant chunks based on the user's question.
- **Context-Based Answers:** Uses Groq's LLM API to generate answers based on retrieved document content.

## Tech Stack

- Python
- PyPDF
- LangChain
- HuggingFace Sentence Transformers
- ChromaDB
- Groq API
- OpenAI Python SDK

## How It Works

The application follows these steps:

1. Loads a PDF document and extracts its text.
2. Splits the extracted text into smaller chunks.
3. Converts the chunks into embeddings.
4. Stores the embeddings and associated metadata in ChromaDB.
5. Converts the user's question into an embedding and retrieves the most relevant chunks.
6. Combines the retrieved text into a context.
7. Sends the context and question to an LLM through the Groq API.
8. Generates an answer based on the retrieved context.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/MohammadEslahi/RAG-PDF-Project.git
```

2. Navigate to the project directory:

```bash
cd RAG-PDF-Project
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root and add your Groq API key:

```env
GROQ_API_KEY=your_api_key_here
```

5. Place your PDF document in the project directory.

6. Run the application:

```bash
python RAG.py
```

## Configuration

The current implementation uses:

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM:** `openai/gpt-oss-120b`
- **Chunk Size:** 1100 characters
- **Chunk Overlap:** 100 characters
- **Retrieved Chunks:** Top 3 results

## Project Status

Completed as a learning project to explore the fundamentals of Retrieval-Augmented Generation and build a working PDF-based Question Answering system.

## Future Improvements

- Support multiple PDF documents.
- Improve retrieval quality.
- Include page references in generated answers.
- Add an interactive question-answering loop.
- Improve context management and prompt design.
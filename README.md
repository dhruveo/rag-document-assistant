# RAG Assignment

## Overview
This project implements a Retrieval-Augmented Generation (RAG) system using Python, Streamlit, SentenceTransformers, and Cohere.

## Features
- Load TXT and PDF documents
- Split documents into chunks
- Generate embeddings using SentenceTransformers
- Perform semantic search using cosine similarity
- Generate answers using Cohere LLM
- Interactive Streamlit interface

## Technologies Used
- Python
- Streamlit
- SentenceTransformers
- LangChain Text Splitters
- Cohere API
- scikit-learn
- PyPDF

## Project Structure

rag_assignment/
├── app.py
├── functions.py
├── notebook.ipynb
├── requirements.txt
├── README.md
└── screenshots/

## How to Run

pip install -r requirements.txt

streamlit run app.py
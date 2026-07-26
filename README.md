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

## 📸 Screenshots

### Home Page
![Home Page](screenshots/home_page.png)

### Document Processing
![Processing](screenshots/input_processing_page.png)

### Generated Answer
![Output](screenshots/output_page.png)

## Demo Video

Watch the RAG Document Assistant in action:

https://github.com/user-attachments/assets/a6b1f65d-608f-4e65-9bf8-83868ea211cc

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

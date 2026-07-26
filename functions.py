import cohere
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_and_chunk_document(file_path, chunk_size=300, overlap=50):
    """
    Loads a TXT or PDF document and splits it into chunks.

    Parameters:
        file_path (str): Path to the document.
        chunk_size (int): Maximum characters per chunk.
        overlap (int): Overlap between chunks.

    Returns:
        list: List of text chunks.
    """

    # Read TXT file
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

    # Read PDF file
    elif file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    else:
        raise ValueError("Unsupported file type. Please provide a TXT or PDF file.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )

    chunks = splitter.split_text(text)

    return chunks

from sentence_transformers import SentenceTransformer
import numpy as np

def create_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    """
    Creates embeddings for a list of text chunks.

    Parameters:
        chunks (list): List of text chunks.
        model_name (str): SentenceTransformer model name.

    Returns:
        list: List of embeddings (list of floats).
    """

    # Load embedding model
    model = SentenceTransformer(model_name)

    # Generate embeddings
    embeddings = model.encode(chunks)

    # Convert NumPy array to Python list
    return embeddings.tolist()

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def search_chunks(query, chunks, embeddings, k=3):
    """
    Searches for the most relevant chunks based on a user query.

    Parameters:
        query (str): User's search query.
        chunks (list): List of document chunks.
        embeddings (list): List of embeddings corresponding to the chunks.
        k (int): Number of top chunks to return.

    Returns:
        list: Top-k most relevant chunks.
    """

    # Load the same embedding model used earlier
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Create embedding for the query
    query_embedding = model.encode([query])

    # Convert embeddings to NumPy array
    embeddings = np.array(embeddings)

    # Compute cosine similarity
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    # Get indices of top-k most similar chunks
    top_indices = similarities.argsort()[-k:][::-1]

    # Return the corresponding chunks
    top_chunks = [chunks[i] for i in top_indices]

    return top_chunks

def generate_answer(query, context, api_key):
    """
    Generates an answer using Cohere based on the retrieved context.

    Parameters:
        query (str): User's question.
        context (str): Retrieved document text.
        api_key (str): Cohere API key.

    Returns:
        str: Generated answer.
    """

    co = cohere.ClientV2(api_key)

    prompt = f"""
You are a helpful assistant.

Use ONLY the information below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

    response = co.chat(
        model="command-a-03-2025",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content[0].text
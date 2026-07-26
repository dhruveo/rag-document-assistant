import streamlit as st

from functions import (
    load_and_chunk_document,
    create_embeddings,
    search_chunks,
    generate_answer
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

html, body, [class*="css"]{
    font-family:'Segoe UI',sans-serif;
}

.main{
    background:#f5f7fb;
}

.hero{
    background:linear-gradient(135deg,#4F46E5,#0EA5E9);
    padding:35px;
    border-radius:18px;
    color:white;
    text-align:center;
    margin-bottom:25px;
    box-shadow:0px 8px 20px rgba(0,0,0,.15);
}

.hero h1{
    font-size:46px;
    margin-bottom:10px;
}

.hero p{
    font-size:18px;
    opacity:.9;
}

.result-card{
    background:#1e293b;
    color:white;
    padding:25px;
    border-radius:15px;
    border-left:6px solid #4F46E5;
    margin-top:20px;
    margin-bottom:25px;
    box-shadow:0 5px 15px rgba(0,0,0,.25);
}

.result-card h2{
    color:white;
}

.result-card p{
    color:#E2E8F0;
    font-size:17px;
    line-height:1.7;
}

.chunk-card{
    background:#1e293b;
    color:white;
    padding:20px;
    border-radius:12px;
    margin-bottom:18px;
    border-left:5px solid #38BDF8;
}

.chunk-card h4{
    color:white;
    margin-bottom:12px;
}

.chunk-card p{
    color:#CBD5E1;
    line-height:1.6;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:10px;
    background:#4F46E5;
    color:white;
    font-weight:bold;
    font-size:18px;
}

.stButton>button:hover{
    background:#3730A3;
}

</style>
""", unsafe_allow_html=True)
    

st.markdown("""
<div class="hero">

<h1>🤖 RAG Document Assistant</h1>

<p>
Ask intelligent questions from your PDF or TXT documents using
Sentence Transformers, Semantic Search and Cohere AI.
</p>

</div>
""", unsafe_allow_html=True)

api_key = st.text_input(
    "Enter your Cohere API Key",
    type="password"
)

st.markdown("### 📄 Upload Document")

uploaded_file = st.file_uploader(
    "",
    type=["txt", "pdf"],
    help="Supported formats: TXT and PDF"
)

if uploaded_file is not None:

    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Document uploaded successfully!")

    query = st.text_input(
    "💬 Ask anything about your document",
    placeholder="Example: What is Retrieval-Augmented Generation?"
    )

    if st.button("🚀 Generate Answer"):

        with st.spinner("Processing document..."):

            chunks = load_and_chunk_document(temp_path)

            embeddings = create_embeddings(chunks)

            results = search_chunks(
                query,
                chunks,
                embeddings,
                k=3
            )
            context = "\n\n".join(results)
            answer = generate_answer(
                query=query,
                context=context,
                api_key=api_key
            )
            st.success("✨ Answer generated successfully!")

        st.markdown(f"""
        <div class="result-card">

        <h2>🤖 AI Generated Answer</h2>

        <p>{answer}</p>

        </div>
        """, unsafe_allow_html=True)

        st.subheader("📄 Retrieved Chunks")

        for i, chunk in enumerate(results, start=1):

            with st.expander(f"📄 Source Chunk {i}", expanded=(i == 1)):
                st.write(chunk)

        st.markdown("""
        <hr>

        <center>
        Built with ❤️ using Streamlit, Sentence Transformers & Cohere
        </center>
        """, unsafe_allow_html=True)
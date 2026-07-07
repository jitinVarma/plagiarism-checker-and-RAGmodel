import streamlit as st
import fitz
from sentence_transformers import SentenceTransformer
import chromadb
from judge import get_verdict, answer_question


st.title('Plagiarism Checker')


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="corpus",
    metadata={"hnsw:space": "cosine"}
)

# ── Step 1: Always shown — build the corpus ──────────────────
st.header("Step 1: Upload Reference Documents")
uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if st.button("Process Documents"):
    for file in uploaded_files:
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()

        chunks = chunk_text(text)
        vectors = model.encode(chunks)

        for i, chunk in enumerate(chunks):
            collection.add(
                ids=[f"{file.name}_chunk_{i}"],
                documents=[chunk],
                embeddings=[vectors[i].tolist()],
                metadatas=[{"source": file.name}]
            )

        st.write(f"Stored {len(chunks)} chunks from {file.name}")

    st.success(f"Total chunks in corpus: {collection.count()}")


st.divider()

# ── Mode selector ──────────────────────────────────────────
mode = st.radio("What do you want to do?", ["Check Plagiarism", "Ask Questions"])

model_choice = st.radio("Choose LLM", ["ollama", "flan-t5"])

st.divider()


# ── Mode 1: Plagiarism Check ─────────────────────────────────
if mode == "Check Plagiarism":
    st.header("Check Text for Plagiarism")

    input_type = st.radio("Choose input type", ["Paste Text", "Upload PDF"])

    query_text = ""

    if input_type == "Paste Text":
        query_text = st.text_area("Paste text to check")

    elif input_type == "Upload PDF":
        query_pdf = st.file_uploader("Upload a PDF to check", type="pdf", key="query_pdf")
        if query_pdf:
            doc = fitz.open(stream=query_pdf.read(), filetype="pdf")
            query_text = ""
            for page in doc:
                query_text += page.get_text()
            st.write(f"Extracted {len(query_text)} characters from {query_pdf.name}")

    if st.button("Check Plagiarism"):
        query_chunks = chunk_text(query_text)
        query_vectors = model.encode(query_chunks)

        flagged_count = 0   # NEW: counts how many chunks had a match

        for i, query_vector in enumerate(query_vectors):
            results = collection.query(
                query_embeddings=[query_vector.tolist()],
                n_results=5
            )
            st.subheader(f"Query Chunk {i+1}")

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            found_match = False
            for doc, meta, dist in zip(documents, metadatas, distances):
                similarity = 1 - dist
                if similarity >= 0.70:
                    found_match = True
                    verdict = get_verdict(query_chunks[i], doc, model_choice)
                    st.write(f"Similarity: {similarity:.2f}")
                    st.write(f"Source: {meta['source']}")
                    st.write(f"Verdict: {verdict}")
                    st.write(f"Text: {doc}")
                    st.divider()

            if found_match:
                flagged_count += 1   # NEW: this chunk had at least one match
            else:
                st.write("No matches above threshold for this chunk.")

        # NEW: overall summary, shown once at the very end
        percentage = (flagged_count / len(query_chunks)) * 100
        st.divider()
        st.subheader("Overall Result")
        st.write(f"{flagged_count} out of {len(query_chunks)} chunks flagged ({percentage:.0f}%)")

        if percentage > 20:
            st.error("⚠️ This text might be copied.")
        else:
            st.success("✅ This text appears original.")

# ── Mode 2: Ask Questions ────────────────────────────────────
elif mode == "Ask Questions":
    st.header("Ask Questions About Your Documents")
    question = st.text_input("Ask a question about the uploaded documents")

    if st.button("Get Answer"):
        question_vector = model.encode([question])[0]

        results = collection.query(
            query_embeddings=[question_vector.tolist()],
            n_results=5
        )

        retrieved_chunks = results["documents"][0]
        sources = results["metadatas"][0]

        answer = answer_question(question, retrieved_chunks, model_choice)

        st.write("**Answer:**", answer)

        with st.expander("See source chunks used"):
            for chunk, meta in zip(retrieved_chunks, sources):
                st.write(f"From: {meta['source']}")
                st.write(chunk)
                st.divider()
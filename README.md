# Plagiarism Checker

A semantic plagiarism detection tool that checks submitted text against
a reference document corpus using vector embeddings and LLM-based verdicts.
Runs entirely locally — no data leaves your machine, no API keys required.

## Features

- Upload multiple reference PDFs to build a searchable corpus
- Check submitted text (pasted or PDF) for similarity against the corpus
- Matches are scored using cosine similarity and classified by an LLM as
  copied / paraphrased / coincidental
- Choose between two local LLMs for verdicts: Ollama (qwen3:4b) or flan-t5-large
- Ask questions about your uploaded documents (retrieval-based Q&A)
- Every match shows the exact source file it came from

## How it works

1. **Upload reference PDFs** (Step 1) — each document is split into overlapping
   chunks (~500 characters), embedded using `all-MiniLM-L6-v2`, and stored in a
   local vector database (ChromaDB), tagged with its source filename.

2. **Choose a mode:**
   - **Check Plagiarism** — paste text or upload a PDF to check. It's chunked
     and embedded the same way, then compared against the corpus. Matches
     scoring 0.70 or higher in cosine similarity are flagged and sent to the
     chosen LLM for classification (copied / paraphrased / coincidental). An
     overall verdict is shown based on what percentage of the submission was
     flagged.
   - **Ask Questions** — ask a question about the uploaded documents; relevant
     chunks are retrieved and used as context for the LLM to generate a
     grounded answer.

## Setup

1. Install dependencies:

pip install -r requirements.txt

2. (Optional) If you want to use Ollama as your LLM judge, install it separately
   from https://ollama.com and pull the model:
   ollama pull qwen3:4b

If you'd rather skip this, just select **flan-t5** in the app — no extra
   setup needed, it runs entirely through the `transformers` library.

3. Run the app: streamlit run home.py

## Notes

- First run will download the MiniLM (~80MB) and, if selected, flan-t5-large
  (~3GB) models automatically — one-time only, then fully cached locally.
- Everything runs on your own machine — no API keys, no internet needed after
  initial setup.
- A sample PDF is included in `documents/` for quick testing.
- Cosine similarity threshold is set to 0.70 in `home.py` (search for
  `similarity >= 0.70`) — adjustable if you want stricter or looser matching.
- The `extras/` folder contains earlier development/test scripts, kept for
  reference — not required to run the app.

## Known Limitations

- MiniLM is a small, fast embedding model — it reliably catches copied and
  lightly reworded text, but very heavily paraphrased content may score below
  the similarity threshold. Larger embedding models could improve this at the
  cost of speed.
- flan-t5-large sometimes gives less consistent verdicts than Ollama on
  ambiguous cases, as it's a smaller/older model.
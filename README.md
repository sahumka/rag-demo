# RAG Demo (Local)

A local Retrieval-Augmented Generation demo that:

- Reads a PDF
- Chunks content
- Embeds chunks
- Indexes with FAISS
- Answers questions using a local GPT4All model

## Current Status

This is a functional prototype for learning and demos.  
It currently uses local absolute Windows paths in `rag_demo.py`, so it is machine-specific until parameterized.

## Files

- `rag_demo.py` - main RAG script
- `docs/sample.pdf` - sample source document
- `run_rag_demo.ps1` - local run helper

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place your `.gguf` model file in this folder (or update paths in `rag_demo.py`).
4. Run:

```bash
python rag_demo.py
```

Optional environment variables:

- `RAG_PDF_FILE` (path to your input PDF)
- `RAG_MODEL_FOLDER` (folder containing your `.gguf` model)
- `RAG_MODEL_NAME` (model filename)

## Notes for GitHub

- Do not commit large local model binaries (`*.gguf`) to a normal repo.
- Keep example docs small and non-sensitive.
- Prefer environment variables or config for file/model paths.

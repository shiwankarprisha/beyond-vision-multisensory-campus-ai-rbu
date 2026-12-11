# MIT Lecture Understanding System

Run everything from the main BeyondVision folder, inside .venv_lecture.

    python lecture_system/extract_audio.py        # skips WAVs that exist
    python lecture_system/transcribe.py           # skips transcripts that exist
    python lecture_system/chunk_text.py
    python lecture_system/create_embeddings.py    # one FAISS index for all lectures
    python lecture_system/retrieve.py "What is a variable?"
    python lecture_system/ask_question.py "What is a variable?" --lecture 1
    python lecture_system/summarize.py
    streamlit run lecture_system/app.py

Optional LLM (PowerShell):
    $env:LLM_PROVIDER="anthropic"; $env:ANTHROPIC_API_KEY="your-key"
    $env:LLM_PROVIDER="ollama"                    # local model, after: ollama pull llama3.2

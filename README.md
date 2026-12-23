# EduMind AI

Local AI-powered study assistant built with Streamlit, LangChain, ChromaDB, and Ollama.

## Project Structure

```text
.
├── app.py              # Streamlit UI entry point
├── config.py           # Model and chunking configuration
├── requirements.txt    # Python dependencies
├── core/               # Core modules (PDF reading, chunking, RAG, study, DB)
├── data/               # Local data directory (git-ignored)
└── tests/              # Unit tests
```

## Setup

1. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`). You should see the **EduMind AI** title and five tabs: **Upload**, **Chat**, **Topics**, **Quiz**, and **Progress**.

# Resume Analyser

Upload a resume (PDF or TXT) and paste a job description to get a weighted match score, matched/missing skills with evidence quotes, honest improvement suggestions, and a downloadable Markdown report.

## Stack

- **Python**
- **LangChain**: PDF/TXT loading (`PyPDFLoader`, `TextLoader`), chunking (`RecursiveCharacterTextSplitter`), Gemini chat/embedding calls, and structured outputs
- **LangGraph**: Explicit 5-step `StateGraph` workflow with conditional branching
- **ChromaDB**: Ephemeral vector store for RAG retrieval of resume lines per requirement
- **Single Agent Tool**: `calculate_match_score(...)` invoked via `create_agent` (weighted: `must-have = 2x`, `nice-to-have = 1x`)
- **Streamlit**: Custom dark slate + teal UI (`.streamlit/config.toml`) with skill cards, sample JD loader, Markdown report download, and tailored PDF export
- **ReportLab**: Generates clean, ATS-friendly, single-column PDF resumes tailored to the target job description

## Workflow

```text
START
  └─► extract    (extract top requirements + must-have/nice-to-have priority)
        └─► retrieve   (query ChromaDB for matching resume lines per requirement)
              └─► evaluate   (mark each skill matched/missing with quoted evidence)
                    └─► calculate  (agent calls weighted calculate_match_score tool)
                          ├─► score < 100  ─► suggest (prioritizes missing must-haves) ─► END
                          └─► score == 100 ─► END
```

## Key Design Decisions

- **Why Gemini API instead of a local open-source model (Ollama)?** I initially tested running an open-source model locally, but switched to the Gemini API (`gemini-3.5-flash-lite` + `gemini-embedding-001`) due to local compute constraints (slower CPU inference across per-skill evaluations) and stronger reliability on structured JSON outputs and tool calling.
- **Why weighted scoring inside a `@tool`?** Separating LLM evaluation from deterministic Python arithmetic avoids hallucinated percentages, while weighting `must-have` skills at 2x and `nice-to-have` skills at 1x reflects how recruiters actually screen candidates.
- **Why Unicode NFKC normalization?** Job descriptions copied from LinkedIn or PDFs often contain styled bold Unicode characters (e.g., `𝗔𝗦𝗥`, `𝗣𝘆𝘁𝗵𝗼𝗻`). Normalizing both resume and JD text ensures cleaner embeddings and more accurate ChromaDB retrieval.

## Setup

1. Activate your virtual environment (or create a fresh one):

   ```powershell
   cd c:\Users\singh\Desktop\resume
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure `.env`:

   ```env
   GOOGLE_API_KEY=your_google_api_key
   # Optional overrides:
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_EMBEDDING_MODEL=gemini-embedding-001
   ```

4. Run the Streamlit app:

   ```powershell
   streamlit run resume_app.py
   ```

## Files

- `.streamlit/config.toml` — custom dark slate and teal theme
- `common.py` — environment loading, Unicode normalization, Gemini LLM/embeddings factories, LangChain resume loader, and ChromaDB indexing helper
- `tailor.py` — structured `TailoredResume` schema, anti-fabrication tailoring prompt, Markdown renderer, and ReportLab PDF builder
- `resume_app.py` — weighted `calculate_match_score` tool, LangGraph workflow, Before vs After comparison, report generator, and Streamlit UI
- `requirements.txt` — Python dependencies

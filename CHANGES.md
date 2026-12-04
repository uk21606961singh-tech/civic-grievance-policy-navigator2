# What changed and why

## 1. Bugs fixed (things that were broken or unsafe)

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | `pages/1_Civic_Grievance.py` | **Uploaded images were never sent to the AI.** `files` was built but not passed to `client.post(...)`, so only the text was analysed. | The page now calls the service directly with the file bytes. |
| 2 | same | `response = client.post(...)` sat outside the `with`/`else` block → `NameError` whenever the API key was invalid; also fragile Flask `test_client` hack. | Removed; direct function call with proper error handling. |
| 3 | same | The result lived inside `if submit_button:`, so clicking **Download** re-ran the script and made the result disappear. | Result stored in `st.session_state`. |
| 4 | `ai_service_rag.py` | `_get_retriever` fell back to **any other chat's** retriever → one user's/chat's documents could answer another's questions. | Strict per-thread indexes, no fallback. |
| 5 | same | The LLM supplied `thread_id` as a tool argument (it could invent one). | Thread id is read from the LangGraph config inside the tool. |
| 6 | `2_Policy_Navigator.py` | User API key was written to `os.environ` → **shared by every visitor** of the server. | Per-session in-memory registry; never in `os.environ` or the DB. |
| 7 | `ai_service_rag.py` | Embeddings read `GOOGLE_API_KEY` while the LLM used `GEMINI_API_KEY`; a user key was never used for embeddings. App crashed at import if the env key was missing. | One `resolve_api_key()`; keys passed explicitly; lazy checks. |
| 8 | `ai_service_rag.py` / page | Three different DB paths (`chatbot.db` relative to cwd, `backend_rag/chatbot.db`, `../chatbot.db`) → "Clear history" cleared the wrong file. Unused `SqliteSaver.from_conn_string` context manager. | Single `data/chatbot.db`; proper `delete_thread` / `clear_all_history`. |
| 9 | same | Index was in memory only: lost on restart; one PDF per chat replaced the previous. | Persistent FAISS per chat, multiple PDFs, manifest. |
| 10 | same | No system prompt, unbounded history, uploader files leaked into newly created chats. | System prompt (cite or say "not found"), history trimming, per-chat uploader key. |
| 11 | `ai_service.py` | `debug=True` on `host="0.0.0.0"` (Werkzeug debugger = remote code execution); raw exceptions returned to clients; imports Streamlit for no reason. | Debug/host opt-in; generic errors; Streamlit import removed. |
| 12 | PDF builder | A `<`, `&` or `₹` in the letter crashed or garbled the PDF. | XML-escaping, CP1252-safe text, regression tests. |
| 13 | `.gitignore` | Contains unresolved merge-conflict markers (`<<<<<<< HEAD`) so patterns are broken. | Clean, merged file. |
| 14 | README / UI | Claimed voice-note support that did not exist; `ai.service.py` vs `ai_service.py`; Gemini "3.8" vs "2.5" inconsistencies. | Voice notes implemented (`st.audio_input`); docs corrected. |

## 2. Improvements

**AI quality**
- Structured output (category, authority, urgency, confidence, location, missing info, citizen summary, letter) in one call, validated and repaired in Python.
- Confidence score + *needs human review* flag; "add these details" suggestions.
- Letter prompt forbids invented measurements/names/legal citations; auto reference number and date.
- Policy answers must cite `(Source: file, p. N)` or say the answer is not in the documents; evidence panel in the UI.
- Web search labels results OFFICIAL (gov.in / nic.in) vs UNVERIFIED.

**Data**
- `evaluation/`: 24 labelled grievances, accuracy / macro-F1 / urgency-within-one metrics, keyword baseline, confusion list, confidence calibration.
- `pages/3_Analytics.py` + `common/analytics_store.py`: anonymised log and dashboard with demo-data loader.

**Responsible AI**: PII masking (phone, e-mail, Aadhaar, PAN), EXIF/GPS stripping, no free text stored, AI-assistance footer on PDFs, per-session rate limit on the shared demo key.

**Engineering**: framework-free service layer, single root `.env`, `.env.example`, 65 unit tests, GitHub Actions CI, clean requirements.

## 3. What was and wasn't verified
- ✅ Ran here: all 65 unit tests (LLM mocked), compile of every file, static check that every cross-module import resolves, baseline evaluation.
- ❌ **Not run here** (sandbox had no network, Streamlit, LangChain or API key): the Streamlit pages, the LangGraph/FAISS backend, and real Gemini calls (structured output, PDF/audio "media" blocks). Please run the app once end-to-end and tell me about any error.
- The baseline score is optimistic (keywords written while looking at the same test set). Gemini numbers must be produced by you: `python -m evaluation.eval_routing`.

## 4. Do these yourself
1. **Rotate your Gemini key** if a `.env` was ever committed: `git log --all --oneline -- '*.env'`. Removing a file doesn't remove it from history.
2. Delete the legacy standalone files (`streamlit.py`, `streamlit_frontend_rag.py`) and the old per-folder `.env` files. A file named `streamlit.py` can shadow the real `streamlit` package.
3. Put your key in a single `.env` at the repo root (see `.env.example`) and set `GEMINI_MODEL` to a model your key can actually use (I couldn't verify "gemini-3.8-flash").
4. Review the labels in `evaluation/grievance_testset.jsonl`; they are my judgement calls.

## 5. Round 2 (second review pass)

| Area | Problem found | Change |
|---|---|---|
| Security | Citizen text, PDF passages and web snippets were fed to the model as plain text, so "ignore your instructions…" inside them could steer it. | Untrusted-data wrapping + forged-tag stripping + system-prompt rule + instruction-like passage flagging (`common/rag_utils.py`). |
| Safety | The model alone decided urgency; an open manhole could be rated MEDIUM. | Deterministic urgency floor (English + Hindi phrases) that can only raise urgency, with a note; 112 banner on CRITICAL. |
| Hallucination | Letter could contain measurements the citizen never gave. | `find_unverified_figures` flags them in the UI ("verify these figures"). |
| Reliability | A civic issue with an empty letter reached the UI as a blank result. | One automatic retry, then a clear 502 error. |
| Performance | A new Gemini client was built for every request. | Client cached per API key. |
| UX | Location was buried in free text. | Dedicated location field (also accepted by the REST API as `location`). |
| RAG | "What is this document about?" is answered poorly by chunk retrieval. | `get_document_overview` tool (stored opening text per PDF). |
| RAG | Duplicate/near-identical chunks wasted context; same filename with different content was silently skipped. | Passage de-duplication; SHA-256 de-duplication with numbered names for clashing filenames; ingest lock. |

Still **not** done (be upfront in your pitch): duplicate-complaint clustering, OCR for scanned PDFs, user accounts, regional-language PDF letters, and real-data evaluation. The urgency/figure checks are heuristics tuned to English and Hindi.

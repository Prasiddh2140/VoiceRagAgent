# Phase 11 — Sarvam Saaras Real STT Integration (Report)

**Scope:** connect the real Sarvam STT API key and make the existing
`/voice/query` path use real Sarvam STT via the official `sarvamai` SDK.
**Status:** COMPLETE. No commit, no deploy, no benchmarks, no model
downloads, no retrieval/evidence changes.

## 1. Files modified

| File | Change |
|---|---|
| `src/rag/stt.py` | Rewritten to use the official `sarvamai` SDK (`SarvamAI`), `saaras:v3`, `mode=transcribe`, lazy one-time client reuse, BCP-47 ↔ RAG language mapping, honest `confidence=None`, missing-key error (`stt_missing_key`), NO silent mock fallback (mock only via `STT_PROVIDER=mock`). |
| `src/rag/api.py` | `load_dotenv(.env)` runs before the STT factory so `SARVAM_API_KEY` is read securely from the local gitignored `.env`; endpoint unchanged otherwise. |
| `requirements.txt` | Added `python-dotenv>=1.0`, `sarvamai>=0.1.30`. |
| `.env.example` | Placeholder `SARVAM_API_KEY=` only (no secret); docs updated for the no-mock-default behavior. |
| `README.md` §6 | Voice section rewritten for Sarvam SDK + explicit no-silent-mock policy. |
| `scripts/rag_api_smoke_test.py` | Pins the spawned test server to `STT_PROVIDER=mock` (dev tests stay deterministic). |
| `scripts/sarvam_stt_test.py` | Loads `.env` like the server; 8 real-STT requests + missing-key test. |
| `scripts/safety_check.py` | PM / Mars / negation safety checks through the same RAGService. |
| `.env` | Created locally (gitignored) with the real `SARVAM_API_KEY` — never committed, never printed. |

## 2. Sarvam SDK version

- `sarvamai==0.1.30` (installed), `python-dotenv==1.2.3` (installed).
- SDK auto-reads `SARVAM_API_KEY` from the environment (`os.getenv("SARVAM_API_KEY")`
  in `SarvamAI.__init__`); the provider passes raw audio bytes to
  `client.speech_to_text.transcribe(file=..., model="saaras:v3", mode="transcribe",
  language_code=...)` — the documented pattern.

## 3. Key loading (no exposure)

- Loaded from `.env` by `load_dotenv` in `api.py` before the STT factory runs.
- Key length 36, `sk_` prefix — verified programmatically; the value itself was
  never printed in any terminal output, log, report, test output, or diff.
- `git check-ignore .env` → ignored (`*.env` rule); `.env` not staged; key not
  present in any repo file except `.env` (full-repo scan returned NONE).

## 4. Real STT test results (8 requests, saaras:v3, transcribe mode)

| # | Lang | Transcript (Sarvam output) | stt_ms | rag_ms | total_voice_ms | Verdict | Citations |
|---|---|---|---|---|---|---|---|
| hin1 | hin | एक मध्यस्थ वह व्यक्ति होता है जो दो पक्षों के बीच बातचीत में मदद करता है। | 832.7 | 67.0 | 899.7 | ANSWERABLE | 2 |
| hin2 | hin | 5 फीट 6 इंच कितने सेंटीमीटर होते हैं? | 559.4 | 31.8 | 591.2 | INSUFFICIENT_EVIDENCE | 0 |
| ben1 | ben | 5 ফুট 6 ইঞ্চি কত সেন্টিমিটার হয়? | 451.7 | 65.9 | 517.5 | ANSWERABLE | 1 |
| ben2 | ben | একজন মধ্যস্থতাকারী এমন একজন ব্যক্তি যিনি দুটি পক্ষের মধ্যে আলোচনায় সহায়তা করেন। | 487.5 | 63.7 | 551.2 | ANSWERABLE | 2 |
| tam1 | tam | சமரசம் செய்பவர் என்பவர் இரண்டு தரப்பினருக்கு இடையே பேச்சுவார்த்தையில் உதவும் நபர் ஆவார். | 540.9 | 88.0 | 628.9 | UNANSWERABLE | 0 |
| tam2 | tam | ஐந்து அடி ஆறு அங்குலம் எத்தனை சென்டிமீட்டர்கள்? | 576.2 | 85.0 | 661.2 | INSUFFICIENT_EVIDENCE | 0 |
| eng1 | eng | Who is the Prime Minister of India? | 298.7 | 72.6 | 371.2 | UNANSWERABLE (refusal) | 0 |
| eng2 | eng | What is the population of Mars? | 338.3 | 86.1 | 424.4 | UNANSWERABLE (refusal) | 0 |

**Result: 8/8 transcripts accurate across Hindi/Bengali/Tamil/English; 5/8
end-to-end PASS.** The 3 non-PASS verdicts are FROZEN RAG verification
coverage on those exact wordings (e.g. spoken "5 फीट 6 इंच कितने सेंटीमीटर
होते हैं" vs the corpus-carrying "5 फीट 6 इंच सेमी") — the transcripts are
perfect and the system honestly refused rather than hallucinating. The
known-good Tamil benchmark query (5115_tam, ANSWERABLE 0.790 in the frozen
judge set) is recommended verbatim for the live demo.

## 5. Transcript accuracy

- Perfect in all 4 languages (native script, correct numerals, correct
  sentence-final punctuation). No garbling, no script mixing.

## 6. STT latency (real, measured)

- mean ≈ 511 ms, p50 ≈ 514 ms (range 299–833 ms; first request 833 ms = SDK
  client cold start). Excluding the cold first request: mean ≈ 465 ms.

## 7. RAG latency (measured separately)

- mean ≈ 70 ms, p50 ≈ 70 ms (range 32–88 ms; includes preprocessing,
  retrieval, verification, generation, citations). Retrieval+verification
  stayed near the frozen ~25–31 ms baseline (smoke test: 25.1 ms avg).

## 8. Total voice latency (backend, measured)

- mean ≈ 581 ms, p50 ≈ 571 ms (range 371–900 ms). Client-observed adds only
  ~3–30 ms API overhead.
- **<200 ms target: NOT achieved. <100 ms: NOT achieved.** Breakdown shows
  the cost is dominated by Sarvam STT network+processing (~511 ms mean,
  ~88% of total); RAG remains ~70 ms. Per the task directive, this is
  reported exactly, not "fixed" by premature optimization.

## 9. Safety results (same RAGService)

- PM adversarial → UNANSWERABLE (no hallucination, 0 citations)
- Mars/unanswerable → UNANSWERABLE
- Negation ("Who was NOT the Prime Minister of India?") via voice path AND
  text path → UNANSWERABLE (negation guard)
- **4/4 refuse correctly.** PM and Mars were additionally verified through
  REAL Sarvam STT (eng1/eng2 above).

## 10. Security verification

- [x] `SARVAM_API_KEY` in local `.env`
- [x] `.env` gitignored (`git check-ignore .env` → `.env`)
- [x] `.env` not staged (`git status --porcelain -- .env` empty)
- [x] Key not in any source file (full-repo scan → NONE outside `.env`)
- [x] Key not in frontend / README / reports / requirements
- [x] `.env.example` contains only the empty placeholder
- [x] Key never printed in logs / tests / diffs (only booleans/lengths)
- [x] No commit created

## 11. End-to-end status

Works: audio → `/voice/query` → Sarvam Saaras (real) → transcript → existing
RAGService → evidence verification → answer/refusal + citations → frontend
structure (`transcript`, `language`, `stt_confidence`=null, `answer`,
`verdict`, `support_score`, `citations`, `latency{stt_ms, rag_ms,
total_voice_ms}`, `metadata{provider, language_probability, capture_ms,
rag_latency}`). Browser mic (MediaRecorder → webm/opus base64) sends the same
payload format as the tested audio files; the physical-mic browser check
requires a human/device — the backend path is fully exercised.

## 12. Blockers

None functional. Notes: real-STT end-to-end latency (~580 ms p50) exceeds the
200 ms target, dominated by Sarvam STT (~510 ms) — flagged per instructions,
no optimization attempted. Live-demo Tamil should use the exact 5115_tam
phrasing (known ANSWERABLE). Whisper/OpenAI path fully removed in Phase 10/11.

## Verified untouched (frozen)

Phase 7B retrieval, EvidenceVerifier, FAISS indexes, production corpus,
benchmark artifacts, RAGService retrieval/evidence logic, `data/production/**`,
`phase6/model_free/**` — none modified. No new models downloaded.
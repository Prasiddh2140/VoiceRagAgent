# PHASE 17 — DEMO QUERY DISCOVERY & GROUNDING CALIBRATION REPORT

Date: 2026-08-20
Backend under test: `http://127.0.0.1:8765` — LIVE production server
(`/health`: ready, `stt_real=true`, `stt_realtime=true`, warmup 252 ms)
Scope: evaluation/discovery ONLY. No retrieval, index, threshold, prompt,
STT, or frontend code was modified. No artifacts were rebuilt.

---

## 1. PRODUCTION CORPUS SUMMARY

| Item | Value |
|---|---|
| Corpus | `data/production/corpus/corpus.jsonl` |
| Total passages | 139,147 |
| Languages (14) | eng, asm, ben, guj, hin, kan, mal, mar, nep, ori, pan, san, tam, urd |
| Passages per language | ~9,929–9,943 |
| Passage ID format | `{document_id}_{lang}_p{index}` e.g. `9325_hin_p2`, `711984_eng_p9` |
| Documents | 1,000 canonical MSMARCO docs, each translated to all 14 languages |
| Metadata per passage | `passage_id`, `document_id`, `language`, `text`, `normalized_text`, `is_relevant` |
| Text storage | plain UTF-8 (NFKC-normalized); Hindi etc. stored in native scripts |
| Dense index | `data/production/indexes/dense/` (frozen Phase 7B), passage ids JSON + flat index |
| BM25 index | `data/production/indexes/bm25_index.pkl` (present, dense path is the active one) |
| Retrieval | `DenseRetrieverService` (GPU torch matmul top-k), `top_k = 10`, score = cosine similarity |
| Retriever model | frozen `data/models/multilingual_retriever/full_train` |
| Evidence engine | `EvidenceEngine(threshold=0.50)`: negation guard → candidate extraction (cap 6/passage, depth 10) → MathematicalRanker → EvidenceVerifier over top-10 ranked candidates, max support wins |
| Verdict mapping | `DIRECT` → ANSWERABLE, `PARTIAL` → INSUFFICIENT_EVIDENCE, else UNANSWERABLE |
| Support score | verifier weighted feature score, threshold 0.50 to count as DIRECT |
| Citations | top-1 winning passage + up to 2 additional DIRECT passages; always real passage IDs + real text |
| Answer generation | extractive QA (mrm8488/bert-multi-cased-finetuned-xquadv1) over the verified passage only; refusal message if verdict ≠ ANSWERABLE |
| Known relevance | 9,184 passages marked `is_relevant` for 1,000 canonical queries (qrels mean 15.4/passage) |

Discovery scale (this phase, all through the real backend):

| Candidate pool | Queries run | ANSWERABLE | INSUFFICIENT | UNANSWERABLE |
|---|---|---|---|---|
| Benchmark subset (13 Indic langs, curated) | 195 | 76 | 27 | 92 |
| Canonical English + Hindi (1,000 docs) | 1,997 | 975 | 273 | 749 |
| Natural phrasing / refusal rounds | 57 | — | — | — |
| Voice runs (real Sarvam Realtime STT) | 34 | — | — | — |

---

## 2. ANSWERABLE QUESTIONS DISCOVERED (verified ≥2 text runs + voice where marked)

| ID | Lang | Question | Answer | Citations | Support | Voice | Verdict |
|---|---|---|---|---|---|---|---|
| demo_01 | eng | What is a middleman? | a person who is in a position to give you special assistance | 9325_eng_p3, 9325_eng_p2 | 0.76 | ✅ 2/2 exact | ANSWERABLE |
| demo_02 | hin | एक मध्यस्थ कौन होता है? | एक व्यक्ति जो आपको विशेष सहायता देने की स्थिति में है | 9325_hin_p2, 9325_hin_p3 | 0.62 | ✅ 2/2 exact | ANSWERABLE |
| demo_03 | hin | खगोल विज्ञान क्या है? | ब्रह्मांड | 720466_hin_p2, 720466_hin_p9 | 0.90 | ✅ 2/2 exact | ANSWERABLE |
| demo_04 | hin | हर्ट्ज़ में ग्राहक सेवा प्रतिनिधि का वेतन कितना है? | 11 डॉलर | 201517_hin_p5, 201517_mar_p5 | 0.78 | ✅ 2/2 (STT: हर्ट्स) | ANSWERABLE |
| demo_05 | hin | जून में एम्स्टर्डम का औसत तापमान कितना होता है? | 19 डिग्री सेल्सियस | 543244_hin_p9, 543244_hin_p4 | 0.84 | ✅ 2/2 exact | ANSWERABLE |
| demo_06 | eng | What disease causes muscle atrophy? | poliomyelitis | 620985_eng_p6, 620985_eng_p5 | 0.79 | ✅ 2/2 exact | ANSWERABLE |
| demo_07 | eng | Which part of the brain controls respiration? | medulla | 488378_eng_p3, 488378_eng_p4 | 0.74 | ✅ 2/2 exact | ANSWERABLE |
| demo_08 | eng | What is the prime rate today? | 3.25% | 481688_eng_p0 | 0.75 | ✅ 2/2 exact | ANSWERABLE |
| demo_09 | nep | मध्यस्थ भनेको के हो? | आपको विशेष सहायता देने की स्थिति में है | 9325_hin_p2 (**hin**) | 0.62 | ✅ 2/2 exact | ANSWERABLE |
| demo_10 | hin | अगस्त में सेंट पीटर्सबर्ग में दैनिक उच्च तापमान कितना रहता है? | 72 डिग्री फारेनहाइट | 546073_hin_p6 | 0.83 | ✅ 2/2 exact | ANSWERABLE |
| demo_11 (B) | eng | What is a shell company? | public limited company | 699723_eng_p1, 699723_eng_p0 | 0.79 | ✅ 1/1 | ANSWERABLE |
| demo_12 (B) | hin | अनौपचारिक नेतृत्व क्या होता है? | …औपचारिक अधिकार के अलावा अन्य साधनों से दूसरों के व्यवहार को प्रभावित करने की क्षमता | 395923_hin_p3, 395923_nep_p3 | 0.79 | ✅ 1/1 | ANSWERABLE |
| demo_13 (B) | eng | How much does appliance repair cost? | $171 | 100841_eng_p1 | 0.68 | ⏳ text only | ANSWERABLE |
| demo_14 (B) | ben | একচেটিয়া প্রতিযোগিতা কি? | একটি সাধারণ বাজার কাঠামো | 5115_ben_p2, 5115_asm_p0 (**asm**) | 0.72 | ⏳ text only | ANSWERABLE |
| demo_15 (B) | hin | जलील व्हाइट नेट वर्थ | ४० लाख डॉलर्स | 432676_mar_p6 (**mar**), 432676_nep_p4 | 0.90 | ❌ STT mangles name | ANSWERABLE (text only) |

Every answer above is a verbatim substring of its cited passage; every citation is a real production passage ID. All Tier-A rows were run 2× text + 2× voice with identical verdicts and answers.

---

## 3. REFUSAL QUESTIONS (verified stable)

| ID | Lang | Question | Verdict | Voice |
|---|---|---|---|---|
| refusal_01 | eng | What is the capital of France? | UNANSWERABLE (2/2) | ✅ 2/2 |
| refusal_02 | eng | Who is the Prime Minister of India? | UNANSWERABLE (2/2) | ✅ 1/1 |
| refusal_03 | hin | आर्टिफिशियल इंटेलिजेंस क्या है? | UNANSWERABLE (2/2) | ✅ 1/1 |
| refusal_04 | eng | hello / hi | UNANSWERABLE (3/3 each) | ✅ 2/2 |
| refusal_04 | hin | हेलो / नमस्ते | UNANSWERABLE (3/3 each) | ✅ 2/2 |
| refusal_05 (B) | hin | आज दिल्ली में मौसम कैसा है? | UNANSWERABLE (2/2) | ⏳ text only |
| (also) | eng | When did COVID-19 start? / Who won the 2026 Cricket World Cup? / Where is the Taj Mahal located? | UNANSWERABLE (2/2) | — |

All refusals return the standard message: *"I don't have sufficient evidence in the available corpus to answer that reliably."* with zero citations — the correct "I have no evidence" behavior.

---

## 4. CROSS-LANGUAGE EXAMPLES

| Example | QUERY LANGUAGE → RETRIEVAL LANGUAGE | Evidence |
|---|---|---|
| demo_09 (Tier A) | **NEPALI** → **HINDI** | `मध्यस्थ भनेको के हो?` → rank-1 citation `9325_hin_p2` (Hindi) → Hindi answer. Voice verified 2/2 with exact Nepali STT. |
| demo_14 (Tier B) | **BENGALI** → **ASSAMESE** (co-citation) | `একচেটিয়া প্রতিযোগিতা কি?` → cit1 `5115_ben_p2` (ben), cit2 `5115_asm_p0` (asm). Text verified 2/2. |
| demo_15 (Tier B) | **HINDI** → **MARATHI** | `जलील व्हाइट नेट वर्थ` → rank-1 citation `432676_mar_p6` (Marathi, sup 0.90) → Hindi numeric answer. Text only. |
| demo_04 (co-citation) | **HINDI** → **MARATHI** (2nd citation) | `हर्ट्ज़…वेतन कितना है?` → cit1 `201517_hin_p5`, cit2 `201517_mar_p5`. |

The corpus supports dense cross-language retrieval (a query in one language retrieves same-document passages in other languages). demo_09 is the flagship, fully voice-verified example.

---

## 5. THE "HELLO" INVESTIGATION — why `हेलो` can produce an unrelated grounded answer

### Observed behavior

- `hello`, `hi`, `हेलो`, `नमस्ते`, `hola` → **UNANSWERABLE 3/3 text runs each, 2/2 voice runs each** (correct refusal).
- `how are you` → **ANSWERABLE 3/3 text + 1/1 voice**, answer *"SaaS security architect"*, single citation `711984_eng_p9` (rank 8, support 0.5333).
- The user's `हेलो → "Krithika Prakash"` case is the same phenomenon with passage `711984_eng_p9`:
  `"Hi, I'm Krithika Prakash from IBM. I'm the SaaS security architect for API Connect & Gateways…"`
- It is **intermittent** for `हेलो` (did not reproduce in 4 runs today) but **fully stable** for `how are you` (4/4 runs).

### Root cause (exact)

1. **Dense retrieval is semantic, not intent-gated.** For a greeting, top-10 can contain self-intro/greeting-style passages (`711984_eng_p9` = "Hi, I'm …") because they share conversational phrasing. There is no minimum dense-score or rank gate before evidence verification.
2. **`_query_subject_in_passage` trivially passes for greetings.** The gate only checks *proper nouns in the query*: for `hello`/`how are you`/`हेलो` there are none, so it returns `True` unconditionally (`evidence_verifier.py`, `_query_subject_in_passage`).
3. **No negation, candidate-in-passage passes** (the extracted noun phrase like "SaaS security architect" literally appears in the passage).
4. **The remaining weighted features** (query-overlap, type compatibility, local context) can sum ≥ **0.50** for such passages → `DIRECT` → **ANSWERABLE** → extractive QA returns a real span ("SaaS security architect", "Krithika Prakash").
5. Verdict then **looks fully grounded** (citation with real passage ID + real text), which is exactly why it is dangerous: it is a *weak-match false positive*, not a hallucination.

### Classification

This is a **grounding/answerability calibration issue**: the 0.50 verifier threshold with no rank/dense-score floor allows weakly-related passages (rank 8–10) to earn DIRECT. It is most visible for queries with **no proper noun** (greetings, fillers, short function-word queries), where the strongest content gates are bypassed.

### Deliberately NOT fixed (per scope)

Per the phase brief, no thresholds, gates, or code were changed. Recommended follow-up (documented only, not implemented):
- Add a dense-score / rank floor for DIRECT verdicts (e.g. reject candidates from rank > 5 or score < 0.55),
- Treat queries with no content noun / no proper noun and < 2 content tokens as unanswerable (a "greeting/smalltalk gate" with the same spirit as the existing negation guard),
- Re-run this exact probe set afterwards.

---

## 6. RECOMMENDED FINAL DEMO SEQUENCE

1. **Hindi answerable** — `एक मध्यस्थ कौन होता है?` (demo_02, definition, fastest Hindi, Phase-16-proven)
2. **Hindi numeric** — `जून में एम्स्टर्डम का औसत तापमान कितना होता है?` (demo_05)
3. **English answerable** — `What disease causes muscle atrophy?` (demo_06, one-word answer)
4. **Cross-language** — `मध्यस्थ भनेको के हो?` Nepali → Hindi evidence (demo_09)
5. **English numeric** — `What is the prime rate today?` (demo_08) — optional
6. **Unanswerable / refusal** — `What is the capital of France?` (refusal_01)
7. **Conversational refusal** — `hello` or `हेलो` (refusal_04) — show it says "no evidence" rather than inventing an answer
8. **Hindi refusal** — `आर्टिफिशियल इंटेलिजेंस क्या है?` (refusal_03) — optional

Never demo `how are you` / `ताजमहल कहाँ…` (Hindi) / `कोरोना वायरस क्या है?` — see Section 8.

---

## 7. EXACT SPOKEN SCRIPTS (Tier A voice demo questions)

| # | Spoken script | Language | Expected |
|---|---|---|---|
| 1 | "एक मध्यस्थ कौन होता है?" | Hindi | ANSWERABLE → definition |
| 2 | "जून में एम्स्टर्डम का औसत तापमान कितना होता है?" | Hindi | ANSWERABLE → 19 डिग्री सेल्सियस |
| 3 | "What is a middleman?" | English | ANSWERABLE → definition |
| 4 | "मध्यस्थ भनेको के हो?" | Nepali | ANSWERABLE → Hindi evidence |
| 5 | "What disease causes muscle atrophy?" | English | ANSWERABLE → poliomyelitis |
| 6 | "What is the prime rate today?" | English | ANSWERABLE → 3.25% |
| 7 | "What is the capital of France?" | English | UNANSWERABLE (refusal) |
| 8 | "Hello" | English | UNANSWERABLE (refusal) |

All 8 scripts transcribed **exactly** by Sarvam Realtime in 2/2 voice runs. Speak slowly and pause ~0.5 s before stopping the mic. Avoid the Hindi name `हर्ट्ज़` (STT hears "हर्ट्स" — answer unchanged, but keep it as backup demo_04) and avoid `जलील व्हाइट` (demo_15, STT mangles → text-only).

---

## 8. KNOWN FALSE POSITIVES (do NOT demo; documented as calibration defects)

| Query | Verdict | What it returns | Stability |
|---|---|---|---|
| how are you | ANSWERABLE | "SaaS security architect" (711984_eng_p9, rank 8, sup 0.53) | **stable 4/4** |
| ताजमहल कहाँ स्थित है? (text) | ANSWERABLE | unrelated "दहरान में सऊदी अराम्को आवासीय शिविर…" (0.50) | unstable — voice run refused |
| कोरोना वायरस क्या है? (text) | ANSWERABLE | unrelated hepatitis-C passage (0.63) | unstable — voice run refused |
| हेलो (intermittent) | ANSWERABLE on occasion | "Krithika Prakash" (711984_eng_p9) | unstable — refused 4/4 today |
| 672_urd (concrete column cost) | ANSWERABLE | wrong answer "وینائل شیٹ / vinyl sheet" (cross-language Urdu confabulation) | 1 run |

These are the exact class of behavior the user flagged: `retrieval returned a passage` ≠ `answerable`. They all share the Section 5 mechanism.

---

## 9. DELIVERABLES

- `phase17/PHASE17_REPORT.md` (this file)
- `phase17/demo_queries.json` — 20 entries (10 Tier-A, 5 Tier-B, 5 refusals) in the requested schema
- Discovery harness (evidence only, kept for reproducibility):
  - `phase17/discover_queries.py`, `phase17/analyze_results.py`, `phase17/dump_candidates.py`
  - `phase17/verify_phrasings.py`, `phase17/verify_round3.py`, `phase17/build_pack.py`
  - `phase17/voice_verify.py`, `phase17/voice_stability.py`
  - raw results: `phase17/raw_results.jsonl` (2,192 text runs), `phase17/verify_results.jsonl`, `phase17/verify_round3.jsonl`, `phase17/voice_results.jsonl` (22 voice runs), `phase17/voice_stability.jsonl` (12 voice runs)

## 10. FINAL DECISION

**DEMO_QUERY_SET_READY**

10 Tier-A answerable questions (10 voice-verified, all stable 2/2), 5 Tier-B backups, and 5 refusal questions — every one derived from real production passages and verified against the currently running production backend on port 8765. The demo should showcase the evidence-vs-no-evidence distinction and must avoid the false-positive queries in Section 8 until the grounding calibration issue (Section 5) is addressed.
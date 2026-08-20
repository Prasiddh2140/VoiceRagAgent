# PHASE 16.2 — REAL BROWSER E2E DIAGNOSIS & FIX REPORT

Date: 2026-08-20
Scope: diagnose and fix the real-browser voice/typed interaction problem only.
No RAG architecture, retrieval, generation, chunking, indexing, or frozen
artifact changes. Frontend was NOT redesigned.

---

## 1. Browser / environment tested

| Item | Value |
|---|---|
| Browser | Playwright Chromium (real browser, headless) |
| Frontend | `http://127.0.0.1:8123` (static, real `frontend/real/ragClient.js`) |
| Backend | `http://127.0.0.1:8765` — real production backend, Sarvam Realtime STT (`stt_real=true`, `stt_realtime=true`) |
| Flags | `--use-fake-ui-for-media-stream`, `--use-fake-device-for-media-stream`, `--use-file-for-fake-audio-capture=<real WAV>` for speech validation |
| Node | v24.11.1 |

Three scripts (all in `C:\Users\Lenovo\AppData\Local\Temp\opencode\pw\`):
- `browser_test.js` — existing Phase 16.1/16.3 acceptance test
- `repro_diag.js` — reproduces the two real-browser-only failure modes
- `final_validation.js` — real speech (Sarvam-validated fixtures) through the browser mic

## 2. Existing acceptance test (before fix)

The existing `browser_test.js` ran GREEN against the live backend:
typed Enter submits, voice produces real PCM bodies (95,574 / 101,034 bytes),
all 5 flows reach `done`, 25 s idle gap handled, no console errors, no page
errors. **The code works in Chromium with fake-media flags** — which is why
Phase 16.3 looked green. The user's real browser exposes conditions the
fake-media flags mask.

## 3. Reproduced failure modes (direct browser evidence)

### Repro A — suspended AudioContext (Chrome autoplay/user-activation policy)

Simulated: the real `AudioContext` is created already `suspended` (exactly
what Chrome produces when transient user activation has expired, e.g. a slow
microphone permission prompt). Observed in real Chromium + real backend:

- `fresh AudioContext state: suspended`
- mic click → `listening`
- stop click → **POST bodyBytes = 2** (zero audio captured; `onaudioprocess`
  never fires on a suspended context; `ragClient.js` never called `resume()`)
- backend receives ~empty audio → transcript empty, answer empty, state stuck
  in `transcribing` for many seconds → interaction "does not complete correctly"

### Repro B — pending getUserMedia (real microphone permission prompt)

Simulated: `getUserMedia` never resolves until the user answers the browser's
permission prompt (the real-browser first-use condition). Observed:

- after 1st click: `state=listening`, **`micBtn disabled=true`**
- 2nd click: Playwright logs `element is not enabled` — **the button is
  disabled forever**; the user cannot cancel, cannot retry, cannot recover.
  Only a page reload recovers. This is exactly "clicking the microphone
  changes the UI to Listening, but the interaction does not complete".

## 4. Root cause (exact)

Two frontend defects, both invisible under Playwright's fake-media flags:

1. **`frontend/real/ragClient.js` — never resumes a suspended AudioContext.**
   When Chrome creates the context in `suspended` state (autoplay policy,
   expired user activation, slow permission prompt), no audio is captured;
   the stop handler POSTs a ~0-byte PCM body; the backend cannot transcribe
   it (HTTP 400 "No audio was received." / stuck transcribing state).

2. **`frontend/app.js` — pending capture cannot be cancelled.**
   `startCapture()` disables the mic button before `getUserMedia` resolves
   and never re-enables it until resolution. A pending permission prompt
   (or slow grant) bricks the UI in `listening` with a disabled button —
   no cancel, no retry, no error.

No backend, RAG, or architectural defect was found; typed Enter already
worked (verified in every run).

## 5. Minimal fix (frontend only, ~30 lines)

### `frontend/real/ragClient.js` (`startCapture`)
- After creating the `AudioContext`, if `ctx.state === "suspended"`, call
  `ctx.resume()` (with a swallowed failure) and wire the capture graph only
  after the resume attempt.
- In `stop()`: if zero samples were captured, reject with a clear error
  (`MIC_NO_AUDIO`) instead of POSTing an empty body — the UI then shows an
  actionable message instead of a hung/400 interaction.

### `frontend/app.js` (`startCapture` / `stopCapture`)
- The mic button stays **enabled** while `getUserMedia` is pending
  (`capturePending` flag).
- A second mic click while pending cancels cleanly: back to `idle`, and if
  the permission grant arrives later the stream is immediately stopped (no
  zombie capture).

No delays, no timers, no state-machine redesign, no backend change.

## 6. Fix verification (same reproductions, same browser)

- **Repro A (suspended context):** after start `listening` → after stop
  `done`; POST bodyBytes = **92,842**; HTTP 200; real transcript + answer
  rendered. Fix works.
- **Repro B (pending gUM):** after 1st click `listening, disabled=false`;
  after cancel click `idle`; after late grant still `idle` (stream stopped).
  Fix works.

## 7. Typed-flow validation (real browser, real backend)

| Query | Result |
|---|---|
| `एक मध्यस्थ कौन होता है?` (answerable) | GROUNDED, Hindi answer, citations present, retrieval 105–329 ms, total 197–362 ms |
| `What is the capital of France?` (known-unanswerable) | NO RELIABLE ANSWER, refusal text |
| `Who is the Prime Minister of India?` (adversarial) | NO RELIABLE ANSWER |
| `hello` (adversarial) | NO RELIABLE ANSWER |
| Repeat (same page, 2nd typed) | GROUNDED again — no stale state |

Enter → `/query` POST (JSON body visible) → HTTP 200 → parsed → transcript,
answer, citations, language tag, latency, speculation row all rendered;
UI returns to `done`.

## 8. Voice-flow validation (REAL SPEECH via browser mic)

Actual Sarvam-validated utterances decoded to 16 kHz mono WAV and played
through the Chromium fake-mic file device — real browser audio pipeline
(getUserMedia → AudioContext → ScriptProcessor → PCM16 → POST) with real
speech:

| Utterance | Transcript | Verdict | Lang path | Latency | Speculation |
|---|---|---|---|---|---|
| hin1.mp3 (mediator, Hindi, 7.1 s) | `एक मध्यस्थ वह व्यक्ति होता है जो दो पक्षों के बीच बातचीत में मदद करता है। एक मध्यस्थ।` | GROUNDED | HINDI→HINDI | stt 578 / rag 43 / total 623 ms | enabled, discarded→recomputed |
| hin1.mp3 REPEAT (same page) | same utterance | GROUNDED | HINDI→HINDI | stt 580 / rag 54 / total 636 ms | recomputed |
| ben1.mp3 (5 feet 6 inches, Bengali, 4.2 s) | `5 ফুট 6 ইঞ্চি কত সেন্টিমিটার হয়? 5 ফুট` | GROUNDED | BENGALI→ASSAMESE (cross-language) | stt 501 / rag 56 / total 560 ms | — |
| eng1.mp3 (PM of India, English, 3.3 s) | `Who is the Prime Minister of India?` | NO RELIABLE ANSWER | ENGLISH | stt 437 / rag 18 / total 457 ms | — |

PCM bodies 253,952 / 256,682 bytes. Every interaction: `listening → stop →
POST → 200 → done` with transcript, verdict, answer, citations, language
tags, STT/retrieval/total latency and speculation status rendered.

## 9. Repeat-interaction validation

- voice → result → voice again → result (same page, two consecutive Hindi
  utterances): both GROUNDED, no stale capture state, no leak.
- typed → result → typed again → result: both GROUNDED.
- voice → 25 s idle → voice → typed: all `done` (existing acceptance test).

## 10. Regression results

| Check | Result |
|---|---|
| `node --check` on app.js, ragClient.js, hero.js, ragResponses.js | PASS |
| Existing Playwright acceptance test (`browser_test.js`) | PASS — all 5 flows `done`, PCM bodies non-empty (98,304 B each), no console/page errors |
| `scripts/rag_api_smoke_test.py` (standalone, mock-STT config it was designed for, port 8765 free) | **11/11 PASS** (incl. VOICE leg + latency avg 31.6 ms vs ~31 ms baseline) |
| Same smoke test attached to the live real-Sarvam server | 9/11 — VOICE leg by design requires mock STT (`"Real STT (Sarvam) requires 'audio_b64'"`) and latency leg fluctuates under load; not a defect |
| Real backend restarted identically after testing | `/health` ready, real Sarvam STT active |
| Browser console/page errors across all validation runs | NONE |

The old 112-assertion DOM-shim harness no longer exists after Phase 16.3
cleanup (documented as an uncommitted temporary harness); it was not
required.

## 11. Files modified

| File | Change |
|---|---|
| `frontend/real/ragClient.js` | resume suspended AudioContext; empty-capture guard with clear error |
| `frontend/app.js` | cancellable pending capture (button stays enabled; second click cancels; late grant stopped) |

No other files changed. Backend, RAG pipeline, corpus, models, indexes,
and the browser test scripts (temp dir) are untouched.

## 12. Remaining limitations

- **Mic permission prompt**: a first-time visitor must still click "Allow"
  in the browser prompt; the UI now stays cancellable and recoverable, but
  the grant itself is a browser action. If the user denies, the existing
  `MIC_PERMISSION` error message is shown.
- **AudioContext resume** can fail if the browser withholds user activation
  entirely; in that case the empty-capture guard reports "No audio was
  captured" instead of hanging.
- **Smoke test attachment artifact**: running `rag_api_smoke_test.py` while
  the live server occupies 8765 attaches to it (9/11); run it standalone
  (server stopped) for its designed 11/11 (this was also how Phase 16.3
  reported 11/11).
- Retrieval latency variance on this loaded Windows host (Q1 215–315 ms
  under load vs 13–28 ms idle) is machine/environment, not a code issue;
  the frozen pipeline baseline is preserved (31.6 ms measured standalone).

## 13. Conclusion

Phase 16.2 is complete: in a real browser against the real backend, with no
mock data,

```
TYPE  → /query        → REAL RESPONSE → RENDER   ✓ (incl. repeat)
MIC   → RECORD → STOP → /voice/stream → REAL RESPONSE → RENDER ✓ (incl. repeat, real speech)
```

The two real-browser failure modes (suspended AudioContext → empty audio;
un-cancellable pending permission prompt) were reproduced with direct
browser evidence, fixed with a minimal frontend-only change, and re-verified.
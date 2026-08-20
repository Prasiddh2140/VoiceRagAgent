# Phase 15 — Frontend-Only RAG Agent UI (Report)

**Date:** 2026-08-19
**Scope:** complete user-facing website for the Voice-Enabled Multilingual RAG Agent.
Frontend only — no backend connection, no backend file modified.

## What was built

Self-contained static site in `frontend/` (no build tooling, no external dependencies —
no CDN scripts, no package.json, works from a plain static server):

| file | role |
|---|---|
| `frontend/index.html` | page shell: hero, workspace (voice control, pipeline, transcript, answer, sources, performance), about, footer |
| `frontend/styles.css` | full futuristic design system + responsive breakpoints + reduced-motion |
| `frontend/hero.js` | dependency-free Canvas2D ambient hero scene (particle field + constellation links + glow; pauses off-screen, hides under reduced motion) |
| `frontend/mock/ragResponses.js` | isolated mock provider — the only place mock values live |
| `frontend/app.js` | state machine + panel rendering; consumes the provider response shape, never hardcodes values |
| `phase15/INTEGRATION_NOTES.md` | field mapping + gaps for the integration phase |

The existing `src/rag/static/index.html` was **left untouched** (it is the current
connected demo). There was no existing hero/Three.js scene in the repo, so the hero was
built from scratch in the same futuristic language the rest of the product uses.

## Acceptance checklist

- [x] Hero: “Prasiddh Welcomes You” + “Test the RAG Agent” (old subtitle removed — none existed here; no “AI-powered creativity” text anywhere)
- [x] Hero visual style: ambient particle scene, grid, controlled glow — preserved as the site's atmosphere
- [x] Transition: `Enter RAG Agent` button + nav links fade the hero and scroll into the workspace (`body.entered`)
- [x] RAG workspace matches hero (same tokens: `--bg-0`, glass surfaces, thin cyan borders, glow, mono metrics)
- [x] Microphone mock with states: idle “Speak to RAG” → listening → transcribing → retrieving → generating → done “Answer ready” / error
- [x] Mic animation: rings pulse + breathing waves while listening; calmer busy waves while transcribing/retrieving/generating; glow scaled by state — restrained, not a music visualizer
- [x] Final transcript: “YOU SAID” panel with rule divider, language tag (e.g. HINDI), no chat bubbles
- [x] RAG answer: “RAG ANSWER” panel, verdict badge (GROUNDED / NO RELIABLE ANSWER), readable body text
- [x] Sources: numbered cards with passage id, language chip, support score, excerpt, hover state
- [x] Performance: STT FINALIZATION / RETRIEVAL (emphasized cell, larger accent value) / TOTAL — three separate cells
- [x] Speculative retrieval: ✓ REUSED / ↻ RECOMPUTED / — NOT USED (subtle technical chip)
- [x] Pipeline visualization: 01 Listening → 02 Transcribing → 03 Retrieving → 04 Grounding → 05 Answer ready, steps light up as phases progress
- [x] Multilingual: Devanagari/Bengali/Tamil-capable font stack; Hindi mock query renders and lays out cleanly
- [x] Cross-language demo: “QUERY LANGUAGE HINDI → RETRIEVAL LANGUAGE TAMIL” dashed panel (capability demo only; no language detection in the frontend)
- [x] Refusal state: “NO RELIABLE ANSWER”, refusal-toned answer text, “No supporting sources found.”, metrics still shown
- [x] Error state: “Something went wrong · try again”, pipeline reset
- [x] No chat bubbles anywhere (system-observation panels only)
- [x] Responsive: 2-column result grid collapses to 1 column < 820 px; performance grid stacks; mobile-friendly demo bar < 520 px
- [x] Navigation: PRASIDDH / RAG AGENT / ABOUT (single page)
- [x] A11y: mic button `aria-label` + state updates, `aria-live` on label/pipeline/result grid, `:focus-visible`, keyboard Enter on input triggers run, `prefers-reduced-motion` disables animations and the canvas
- [x] Mock data isolated + replaceable: single provider module; provider swap requires no UI changes (see INTEGRATION_NOTES.md §4)
- [x] Demo scenarios selector (English / Hindi / Hindi→Tamil / Refusal / Simulated failure) + free-text input override for state testing

## Tests performed

1. **Syntax:** `node --check` passed for `app.js`, `hero.js`, `mock/ragResponses.js`.
2. **Serving:** `python -m http.server` — all assets returned 200 (`index.html`, `styles.css`, `app.js`, `hero.js`, `mock/ragResponses.js`).
3. **Functional state machine** (Node DOM-shim harness, real app.js + mock provider, 52 assertions, all passed):
   - landing page; enter transition (`body.entered`, status ONLINE);
   - idle → listening → transcribing → retrieving/generating → done, with pipeline step activation;
   - English answerable: transcript, grounded badge, 2 sources, STT 310 ms / retrieval 34 ms / total 381 ms, speculation ✓ REUSED;
   - Hindi: Devanagari transcript + answer, HINDI tag;
   - cross-language: HINDI → TAMIL box visible, Tamil answer;
   - refusal: badge + “No supporting sources found.” + metrics retained;
   - error: error state + label;
   - typed-override: typed question used as transcript, run completes.
4. **One bug found and fixed during testing:** typed questions were not passed to the mock provider (transcript always came from the scenario). Fixed in `app.js` + `mock/ragResponses.js` (`opts.typed`).

## Not connected / not changed (verification)

- No `fetch`, no WebSocket, no `/query`, `/voice/query`, `/voice/stream`, or `/health` calls anywhere in `frontend/`.
- No backend file modified: `src/rag/*` untouched (verified unchanged from Phase 14.1 state); no models, retrieval, or data touched.
- Phase 14/14.1 artifacts (`phase14/`) untouched.

## Correction pass (2026-08-19)

Changes made after review (frontend only, no backend touched):

1. **Mock consistency (CRITICAL).** Typed questions no longer produce mismatched
   transcript/answer pairs. `MockRagProvider.run()` now: (a) matches typed text against the
   built-in scenario transcripts (normalized) and runs that scenario when it matches;
   (b) treats any other typed text as an out-of-knowledge-base query and returns the
   standard consistent refusal (UNANSWERABLE verdict, refusal answer, no citations,
   metrics, speculation ✓ REUSED). The “how are you → Paris answer” case is now
   “how are you → consistent refusal”.
2. **Demo scenario control demoted.** The large DEMO SCENARIO bar is gone from the main
   UI; it is now a small `◈ DEV` toggle in a quiet panel (hidden by default,
   `aria-expanded`, close/open). The product interface shows no test-dashboard controls.
3. **Voice stays dominant.** The typed question is now a single quiet underline input
   below the mic (“OR TYPE A QUESTION”, small muted label) instead of a full bar row.
4. **Language path row populated or hidden.** Every scenario now carries
   `retrievalLanguage` (derived from its sources): ENGLISH → ENGLISH, HINDI → HINDI,
   HINDI → TAMIL (cross-language). Refusal/error have no retrieval metadata → row hidden.
   Empty technical fields are never rendered.
5. **Branding.** Topbar verified as `PRASIDDH / RAG AGENT` (not leftover “DDH”); added
   `white-space: nowrap` so the full word can never be clipped on narrow widths.
6. **Performance order/emphasis.** Cells reordered: RETRIEVAL (primary, hero styling,
   subtle `· SLO` tag) first, then STT FINALIZATION, then TOTAL — all still separate,
   mock values unchanged.
7. **Grounded indicator.** “GROUNDED IN N SOURCES” (N = mock citation count) shown under
   answerable answers; hidden for refusal/error. Counts are never fabricated.
8–10. Visual language, transcript/answer/citations/performance/speculative/multilingual/
   refusal/error states, and the footer line all kept as delivered.
11. **Scenario verification.** Re-run the full functional test suite (now 85 assertions)
   covering: English answerable, Hindi, Hindi→Tamil cross-language, refusal, simulated
   failure, plus typed-consistency (known text → scenario; unknown text → refusal). All
   passed after fixing one `const`-reassignment bug found by the new typed-known-text test.
12–15. No backend files modified, no `/voice/stream` or any network connection, no
   RAG/retrieval/STT changes, no extra features beyond the fixes above.

Files touched in the correction pass: `frontend/index.html`, `frontend/styles.css`,
`frontend/app.js`, `frontend/mock/ragResponses.js` (+ this report).

## Remaining risks / notes

- Canvas scene is a lightweight Canvas2D implementation (no Three.js/WebGPU was present in the repo); swap for the original hero later if one is introduced — the `#heroScene` slot is isolated for that.
- Font rendering of Indic scripts depends on OS fonts (Segoe UI/Noto). On systems without Indic fonts, add a Noto Sans subset later.
- Real browser visual QA (screenshots) not performed — no headless browser available; functional DOM tests cover behavior, CSS was reviewed statically.
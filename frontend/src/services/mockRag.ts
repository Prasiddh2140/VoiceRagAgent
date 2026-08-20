/* ============================================================
   PRASIDDH — mock RAG provider (DEV ONLY).

   Isolated dev/testing mode, reachable exclusively through the
   "MOCK SCENARIOS (DEV ONLY)" switch in the DEV panel. Normal
   interaction always uses the real backend (services/ragClient.ts).
   Never activated silently. Every value here is illustrative demo
   data — it is never mixed into real responses.
   ============================================================ */

import type { RagResponse, RagState } from '../types/rag';

type PhaseCallback = (phase: RagState) => void;

interface MockScenario {
  label: string;
  transcript?: string;
  queryLanguage?: string;
  retrievalLanguage?: string;
  verdict?: string;
  answer?: string;
  citations?: {
    passageId: string;
    title: string;
    language: string;
    excerpt: string;
    supportScore: number;
  }[];
  metrics?: { sttMs: number; retrievalMs: number; totalMs: number };
  speculation?: { enabled: boolean; reused: boolean };
  error?: string;
}

const SCENARIOS: Record<string, MockScenario> = {
  english: {
    label: 'English · answerable',
    transcript: 'What is the capital of France?',
    queryLanguage: 'eng',
    retrievalLanguage: 'eng',
    verdict: 'ANSWERABLE',
    answer:
      'Paris is the capital and largest city of France. It is located along the Seine River and serves as the country’s political, cultural, and economic center.',
    citations: [
      {
        passageId: '25001_eng_p3',
        title: 'World Geography',
        language: 'eng',
        excerpt:
          'Paris, the capital of France, lies on the Seine in the north-central part of the country and is the seat of the national government.',
        supportScore: 0.94,
      },
      {
        passageId: '25001_fra_p1',
        title: 'European Capitals',
        language: 'eng',
        excerpt:
          'As the largest city in France, Paris has long served as the political, cultural, and economic center of the nation.',
        supportScore: 0.87,
      },
    ],
    metrics: { sttMs: 310, retrievalMs: 34, totalMs: 381 },
    speculation: { enabled: true, reused: true },
  },

  hindi: {
    label: 'Hindi · multilingual',
    transcript: 'आप भारत की राजधानी के बारे में बताइए।',
    queryLanguage: 'hin',
    retrievalLanguage: 'hin',
    verdict: 'ANSWERABLE',
    answer:
      'नई दिल्ली भारत की राजधानी है। यह देश का राजनीतिक और प्रशासनिक केंद्र है और भारत सरकार की सभी प्रमुख संस्थाएँ यहीं स्थित हैं।',
    citations: [
      {
        passageId: '70021_hin_p4',
        title: 'भारत के प्रमुख नगर',
        language: 'hin',
        excerpt: 'नई दिल्ली भारत की राजधानी है और यह देश की सरकार का प्रशासनिक केंद्र है।',
        supportScore: 0.93,
      },
      {
        passageId: '70021_hin_p6',
        title: 'राजधानी नगर',
        language: 'hin',
        excerpt:
          'दिल्ली भारत का राजनीतिक केंद्र रहा है जहाँ संसद और सर्वोच्च न्यायालय स्थित हैं।',
        supportScore: 0.81,
      },
    ],
    metrics: { sttMs: 322, retrievalMs: 36, totalMs: 402 },
    speculation: { enabled: true, reused: false },
  },

  crosslang: {
    label: 'Hindi voice → Tamil sources',
    transcript: 'एक मध्यस्थ वह व्यक्ति होता है जो दो पक्षों के बीच बातचीत में मदद करता है।',
    queryLanguage: 'hin',
    retrievalLanguage: 'tam',
    verdict: 'ANSWERABLE',
    answer:
      'ஒரு மத்தியஸ்தர் என்பவர் இரு தரப்பினருக்கும் இடையே பேச்சுவார்த்தையை எளிதாக்கும் ஒரு நடுநிலை நபர் ஆவார்.',
    citations: [
      {
        passageId: '9325_tam_p2',
        title: 'நடுவர் மற்றும் மத்தியஸ்தம்',
        language: 'tam',
        excerpt:
          'மத்தியஸ்தர் என்பவர் சர்ச்சைகளைத் தீர்க்க இரு தரப்பினருக்கும் இடையே பேச்சுவார்த்தையில் உதவும் நடுநிலை நபர்.',
        supportScore: 0.91,
      },
    ],
    metrics: { sttMs: 428, retrievalMs: 41, totalMs: 512 },
    speculation: { enabled: true, reused: false },
  },

  refusal: {
    label: 'Refusal · unanswerable',
    transcript: "Tell me something that isn't supported by the knowledge base.",
    queryLanguage: 'eng',
    verdict: 'UNANSWERABLE',
    answer: "I can't provide a reliable answer from the available knowledge sources.",
    citations: [],
    metrics: { sttMs: 244, retrievalMs: 31, totalMs: 296 },
    speculation: { enabled: true, reused: true },
  },

  error: {
    label: 'Simulated failure',
    transcript: '',
    error: 'The knowledge service did not respond in time.',
  },
};

const PHASE_MS: Record<string, number> = {
  listening: 900,
  transcribing: 700,
  retrieving: 500,
  grounding: 450,
};

const PHASES: RagState[] = ['listening', 'transcribing', 'retrieving', 'grounding'];

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function normalize(s: string): string {
  return (s || '').trim().toLowerCase().replace(/[.,!?;:।？！．；：…]+$/g, '');
}

function toResponse(sc: MockScenario, opts: { typed?: string | null }): RagResponse {
  let transcript = (opts.typed || sc.transcript || '').trim();
  let answer = sc.answer;
  let verdict = sc.verdict;
  let queryLanguage = opts.typed ? undefined : sc.queryLanguage;
  let citations = sc.citations;
  let metrics = sc.metrics;
  let speculation = sc.speculation;

  if (opts.typed) {
    const norm = normalize(transcript);
    const matched = Object.keys(SCENARIOS).find(
      (id) =>
        SCENARIOS[id].transcript && normalize(SCENARIOS[id].transcript || '') === norm,
    );
    if (matched && !SCENARIOS[matched].error) {
      const m = SCENARIOS[matched];
      transcript = m.transcript || '';
      answer = m.answer;
      verdict = m.verdict;
      queryLanguage = m.queryLanguage;
      citations = m.citations;
      metrics = m.metrics;
      speculation = m.speculation;
    } else {
      answer = "I can't provide a reliable answer from the available knowledge sources.";
      verdict = 'UNANSWERABLE';
      queryLanguage = undefined;
      citations = [];
      metrics = { sttMs: 244, retrievalMs: 31, totalMs: 296 };
      speculation = { enabled: true, reused: true };
    }
  }

  return {
    transcript,
    answer,
    verdict,
    language: queryLanguage,
    retrieval_language: sc.retrievalLanguage,
    citations: (citations || []).map((c) => ({
      passage_id: c.passageId,
      text: c.excerpt,
      support_score: c.supportScore,
      language: c.language,
    })),
    latency: metrics
      ? {
          stt_ms: metrics.sttMs,
          rag_ms: metrics.retrievalMs,
          total_voice_ms: metrics.totalMs,
        }
      : undefined,
    speculation: speculation
      ? {
          enabled: speculation.enabled,
          reused: speculation.reused,
          discarded: !speculation.reused,
        }
      : undefined,
  };
}

export const MockRagProvider = {
  mode: 'mock' as const,
  label: 'MOCK SCENARIOS (DEV ONLY)',
  scenarios: SCENARIOS,

  /** run(scenarioId, onPhase, opts) -> Promise<RagResponse> */
  run: async (scenarioId: string, onPhase: PhaseCallback, opts?: { typed?: string | null }): Promise<RagResponse> => {
    const sc = SCENARIOS[scenarioId] || SCENARIOS.english;
    for (const phase of PHASES) {
      onPhase(phase);
      await sleep(PHASE_MS[phase]);
    }
    if (sc.error) {
      const err = new Error(sc.error) as Error & { code?: string };
      err.code = 'SIMULATED_FAILURE';
      throw err;
    }
    return toResponse(sc, opts || {});
  },
};
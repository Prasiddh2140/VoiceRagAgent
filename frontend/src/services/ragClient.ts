/* Real backend RAG client — the ONLY provider used in normal interaction.

   Two real paths:
     - VOICE: browser mic -> 16 kHz mono PCM16 -> POST /voice/stream
       (raw octet-stream body; Sarvam Realtime STT -> RAG pipeline)
     - TYPED: POST /query (JSON) — same RAG pipeline, no STT.

   The production response schema maps straight onto the UI types. Backend
   errors surface as structured errors (never fabricated values). Absent
   fields stay undefined and the UI renders "—".
   ============================================================ */

import type { RagResponse, HealthStatus, Citation } from '../types/rag';

const API_BASE = (
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://127.0.0.1:8765'
).replace(/\/+$/, '');
const SAMPLE_RATE = 16000;

class ApiError extends Error {
  code: string;
  constructor(message: string, code = 'ERROR') {
    super(message);
    this.name = 'ApiError';
    this.code = code;
  }
}

async function readJson(resp: Response): Promise<Record<string, unknown>> {
  try {
    return (await resp.json()) as Record<string, unknown>;
  } catch {
    return {};
  }
}

async function parseError(resp: Response): Promise<never> {
  const body = await readJson(resp);
  const detail = body && typeof body.detail === 'string' ? body.detail : `HTTP ${resp.status}`;
  throw new ApiError(detail, `HTTP_${resp.status}`);
}

/* ---------- health ---------- */

export const checkHealth = async (): Promise<HealthStatus> => {
  try {
    const res = await fetch(`${API_BASE}/health`, { method: 'GET' });
    if (res.ok) {
      const data = await res.json();
      return { status: 'online', details: data };
    }
    return { status: 'offline' };
  } catch {
    return { status: 'offline' };
  }
};

/* ---------- transport ---------- */

async function postVoice(pcm: Blob): Promise<Record<string, unknown>> {
  const url = `${API_BASE}/voice/stream?language=auto&sample_rate=${SAMPLE_RATE}&frame_ms=250&speculate=1`;
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: pcm,
    });
    if (!res.ok) await parseError(res);
    return await res.json();
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Unable to reach the RAG service.', 'NETWORK');
  }
}

async function postTyped(text: string): Promise<Record<string, unknown>> {
  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) await parseError(res);
    return await res.json();
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Unable to reach the RAG service.', 'NETWORK');
  }
}

/* ---------- response normalization (backend schema -> UI types) ---------- */

function normalizeCitations(list: unknown): Citation[] {
  if (!Array.isArray(list)) return [];
  return list.map((c) => {
    const item = (c ?? {}) as Record<string, unknown>;
    return {
      passage_id: typeof item.passage_id === 'string' ? item.passage_id : '',
      text: typeof item.text === 'string' ? item.text : '',
      support_score: typeof item.support_score === 'number' ? item.support_score : undefined,
      language: typeof item.language === 'string' ? item.language : undefined,
    };
  });
}

function normalizeResponse(body: Record<string, unknown>, voice: boolean, typedText?: string): RagResponse {
  const citations = normalizeCitations(body.citations);
  const latency = (body.latency ?? {}) as Record<string, number>;
  const spec = (body.speculation ?? {}) as Record<string, unknown>;

  return {
    transcript: voice
      ? typeof body.transcript === 'string'
        ? body.transcript
        : ''
      : typedText || '',
    language: typeof body.language === 'string' ? body.language : undefined,
    retrieval_language: citations.length ? citations[0].language : undefined,
    verdict: typeof body.verdict === 'string' ? body.verdict : undefined,
    answer: typeof body.answer === 'string' ? body.answer : undefined,
    refusal: typeof body.refusal === 'string' ? body.refusal : undefined,
    citations,
    latency: {
      stt_ms: typeof latency.stt_ms === 'number' ? latency.stt_ms : undefined,
      rag_ms: typeof latency.rag_ms === 'number' ? latency.rag_ms : undefined,
      retrieval_ms: typeof latency.retrieval_ms === 'number' ? latency.retrieval_ms : undefined,
      total_voice_ms: typeof latency.total_voice_ms === 'number' ? latency.total_voice_ms : undefined,
      total_ms: typeof latency.total_ms === 'number' ? latency.total_ms : undefined,
    },
    speculation:
      typeof spec.enabled === 'boolean'
        ? {
            enabled: spec.enabled,
            reused: spec.reused === true,
            discarded: spec.discarded === true,
          }
        : undefined,
  };
}

/* ---------- public API ---------- */

export const submitQuery = async (text: string): Promise<RagResponse> => {
  const body = await postTyped(text);
  return normalizeResponse(body, false, text);
};

export const submitVoiceStream = async (rawAudioPcm16: Blob): Promise<RagResponse> => {
  const body = await postVoice(rawAudioPcm16);
  return normalizeResponse(body, true);
};
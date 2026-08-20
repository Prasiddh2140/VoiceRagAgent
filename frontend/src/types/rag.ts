/* Strict TypeScript interfaces matching the real backend response schema.
   /query  -> answer, verdict, language, support_score, citations,
              latency.{retrieval_ms,total_ms}, metadata
   /voice/stream -> transcript, language, stt_confidence, answer, verdict,
              citations, latency.{stt_ms,rag_ms,total_voice_ms,...}, speculation
   No field is fabricated; absent backend fields stay undefined and the UI
   renders "—". */

export type RagState =
  | 'idle'
  | 'listening'
  | 'transcribing'
  | 'retrieving'
  | 'grounding'
  | 'answered'
  | 'error';

export type Verdict = 'ANSWERABLE' | 'UNANSWERABLE' | 'INSUFFICIENT_EVIDENCE' | string;

export interface Citation {
  passage_id: string;
  text: string;
  support_score?: number;
  language?: string;
  rank?: number;
}

export interface LatencyMetrics {
  stt_ms?: number;
  rag_ms?: number;
  retrieval_ms?: number;
  total_voice_ms?: number;
  total_ms?: number;
}

export interface SpeculationMetrics {
  enabled?: boolean;
  reused?: boolean;
  discarded?: boolean;
  count?: number;
}

export interface RagResponse {
  transcript?: string;
  language?: string;
  retrieval_language?: string;
  verdict?: Verdict;
  answer?: string;
  refusal?: string;
  citations?: Citation[];
  latency?: LatencyMetrics;
  speculation?: SpeculationMetrics;
}

export interface HealthStatus {
  status: 'online' | 'offline' | 'checking';
  details?: Record<string, unknown>;
}

/** 3-letter corpus codes -> display names (source of truth for badges). */
export const LANGUAGE_NAMES: Record<string, string> = {
  eng: 'English', hin: 'Hindi', ben: 'Bengali', tam: 'Tamil',
  mar: 'Marathi', kan: 'Kannada', mal: 'Malayalam', guj: 'Gujarati',
  ori: 'Odia', nep: 'Nepali', pan: 'Punjabi', san: 'Sanskrit',
  urd: 'Urdu', asm: 'Assamese',
};

export function languageName(code?: string): string {
  if (!code) return '—';
  return LANGUAGE_NAMES[code.toLowerCase()] ?? code;
}
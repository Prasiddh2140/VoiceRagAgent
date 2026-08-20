import React from 'react';
import type { LatencyMetrics, SpeculationMetrics } from '../types/rag';

export const PerformancePanel: React.FC<{
  latency?: LatencyMetrics;
  speculation?: SpeculationMetrics;
}> = ({ latency, speculation }) => {
  const sttMs = latency?.stt_ms !== undefined ? `${latency.stt_ms} ms` : '—';
  const ragMs = latency?.rag_ms !== undefined ? `${latency.rag_ms} ms` : latency?.retrieval_ms !== undefined ? `${latency.retrieval_ms} ms` : '—';
  const totalMs = latency?.total_voice_ms !== undefined ? `${latency.total_voice_ms} ms` : latency?.total_ms !== undefined ? `${latency.total_ms} ms` : '—';

  return (
    <div className="w-full bg-gray-950/80 border border-gray-800 rounded-xl p-5 mt-4">
      <div className="flex items-center justify-between mb-4 border-b border-gray-800/80 pb-2">
        <span className="text-xs font-mono tracking-widest uppercase text-gray-400 font-bold">
          PERFORMANCE TELEMETRY
        </span>
        <span className="text-[10px] font-mono text-cyan-400">REAL METRICS</span>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="p-3 rounded-lg bg-black/50 border border-gray-800">
          <div className="text-[10px] font-mono text-gray-500 uppercase">STT FINALIZATION</div>
          <div className="text-sm font-mono font-bold text-gray-200 mt-1">{sttMs}</div>
        </div>

        {/* Primary SLO Emphasis */}
        <div className="p-3 rounded-lg bg-cyan-950/30 border border-cyan-500/40 shadow-[0_0_12px_rgba(0,240,255,0.1)]">
          <div className="text-[10px] font-mono text-cyan-400 uppercase font-bold flex items-center gap-1">
            RETRIEVAL · SLO
          </div>
          <div className="text-base font-mono font-extrabold text-cyan-300 mt-1">{ragMs}</div>
        </div>

        <div className="p-3 rounded-lg bg-black/50 border border-gray-800">
          <div className="text-[10px] font-mono text-gray-500 uppercase">TOTAL VOICE PIPELINE</div>
          <div className="text-sm font-mono font-bold text-gray-200 mt-1">{totalMs}</div>
        </div>

        <div className="p-3 rounded-lg bg-black/50 border border-gray-800">
          <div className="text-[10px] font-mono text-gray-500 uppercase">SPECULATIVE RETRIEVAL</div>
          <div className="text-xs font-mono font-semibold mt-1">
            {speculation?.reused ? (
              <span className="text-emerald-400">✓ REUSED</span>
            ) : speculation?.discarded ? (
              <span className="text-yellow-400">↻ RECOMPUTED</span>
            ) : (
              <span className="text-gray-500">—</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
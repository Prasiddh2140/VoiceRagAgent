import React from 'react';
import { languageName } from '../types/rag';
import type { Citation } from '../types/rag';

export const EvidencePanel: React.FC<{ citations?: Citation[] }> = ({ citations }) => {
  if (!citations || citations.length === 0) return null;

  return (
    <div className="w-full bg-black/40 border border-gray-800 rounded-xl p-5 mt-4">
      <div className="flex items-center justify-between mb-4">
        <span className="text-xs font-mono tracking-widest uppercase text-gray-400 font-bold">
          EVIDENCE / GROUNDED SOURCES ({citations.length})
        </span>
        <span className="text-[10px] font-mono text-gray-500">
          RANKED PASSAGES
        </span>
      </div>

      <div className="space-y-3">
        {citations.map((item, idx) => (
          <div
            key={item.passage_id || idx}
            className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-4 transition-all hover:border-gray-700"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono font-bold text-cyan-400">
                  {String(idx + 1).padStart(2, '0')}
                </span>
                <span className="text-xs font-mono text-gray-300 font-semibold px-2 py-0.5 rounded bg-gray-900 border border-gray-800">
                  {item.passage_id || '—'}
                </span>
              </div>

              <div className="flex items-center gap-2 text-[10px] font-mono">
                {item.support_score !== undefined && (
                  <span className="text-emerald-400 bg-emerald-950/50 px-2 py-0.5 rounded border border-emerald-800/30">
                    SUPPORT {item.support_score.toFixed(2)}
                  </span>
                )}
                {item.language && (
                  <span className="text-gray-400 bg-gray-900 px-2 py-0.5 rounded uppercase">
                    {languageName(item.language)}
                  </span>
                )}
              </div>
            </div>

            <p className="text-gray-300 text-xs sm:text-sm leading-relaxed font-sans font-normal">
              "{item.text}"
            </p>
          </div>
        ))}
      </div>
    </div>
  );
};
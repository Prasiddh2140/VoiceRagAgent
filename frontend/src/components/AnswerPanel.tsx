import React from 'react';
import type { Verdict } from '../types/rag';

interface AnswerPanelProps {
  verdict?: Verdict;
  answer?: string;
  refusal?: string;
}

export const AnswerPanel: React.FC<AnswerPanelProps> = ({ verdict, answer, refusal }) => {
  const content = answer || refusal;
  if (!content) return null;

  const isGrounded =
    verdict !== undefined &&
    verdict.trim().toUpperCase() === 'ANSWERABLE';

  return (
    <div
      className={`w-full rounded-xl p-5 sm:p-6 border transition-all mt-4 ${
        isGrounded
          ? 'bg-gradient-to-b from-gray-900/90 to-gray-950/90 border-emerald-500/30 shadow-[0_0_20px_rgba(16,185,129,0.06)]'
          : 'bg-gradient-to-b from-gray-900/90 to-gray-950/90 border-blue-500/30 shadow-[0_0_20px_rgba(59,130,246,0.06)]'
      }`}
    >
      <div className="flex items-center justify-between border-b border-gray-800/80 pb-3 mb-4">
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono tracking-widest uppercase text-gray-400 font-bold">
            RAG ANSWER
          </span>
        </div>

        {isGrounded ? (
          <span className="px-2.5 py-1 rounded bg-emerald-950/80 border border-emerald-500/40 text-emerald-400 text-xs font-mono font-bold tracking-wider">
            GROUNDED
          </span>
        ) : (
          <span className="px-2.5 py-1 rounded bg-blue-950/80 border border-cyan-500/40 text-cyan-300 text-xs font-mono font-bold tracking-wider">
            NO RELIABLE ANSWER
          </span>
        )}
      </div>

      <div className="text-gray-100 text-base sm:text-lg leading-relaxed font-sans">
        {content}
      </div>

      {!isGrounded && (
        <div className="mt-4 pt-3 border-t border-gray-800/60 text-xs font-mono text-gray-500">
          * Intentional RAG refusal: Available 139k-corpus passages do not contain verified grounding for this specific question.
        </div>
      )}
    </div>
  );
};
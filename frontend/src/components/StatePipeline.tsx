import React from 'react';
import type { RagState, Verdict } from '../types/rag';

const STEPS: { key: RagState; label: string; number: string }[] = [
  { key: 'listening', label: 'LISTENING', number: '01' },
  { key: 'transcribing', label: 'TRANSCRIBING', number: '02' },
  { key: 'retrieving', label: 'RETRIEVING', number: '03' },
  { key: 'grounding', label: 'GROUNDING', number: '04' },
  { key: 'answered', label: 'ANSWER READY', number: '05' },
];

export const StatePipeline: React.FC<{ currentState: RagState; verdict?: Verdict }> = ({
  currentState,
  verdict,
}) => {
  const getStepIndex = (state: RagState): number => {
    switch (state) {
      case 'listening': return 0;
      case 'transcribing': return 1;
      case 'retrieving': return 2;
      case 'grounding': return 3;
      case 'answered': return 4;
      default: return -1;
    }
  };

  const currentIndex = getStepIndex(currentState);
  const answered = currentState === 'answered';

  return (
    <div className="w-full bg-gray-950/60 border border-gray-800/80 rounded-xl p-3 sm:p-4 my-4 backdrop-blur-sm">
      <div className="flex items-center justify-between gap-1 sm:gap-2 overflow-x-auto py-1">
        {STEPS.map((step, idx) => {
          const isActive = idx === currentIndex && !answered;
          const isDone = currentIndex > idx || answered;

          return (
            <div
              key={step.key}
              className={`flex-1 min-w-[100px] flex flex-col items-center p-2 rounded-lg border transition-all duration-300 ${
                isActive
                  ? 'border-cyan-500/80 bg-cyan-950/40 text-cyan-300 shadow-[0_0_12px_rgba(0,240,255,0.2)]'
                  : isDone
                  ? 'border-gray-800 bg-gray-900/40 text-gray-400'
                  : 'border-transparent text-gray-600 opacity-60'
              }`}
            >
              <div className="text-[10px] font-mono text-gray-500 font-bold">{step.number}</div>
              <div className="text-xs font-mono font-medium tracking-wide flex items-center gap-1.5 mt-0.5">
                {isActive && <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-ping" />}
                {step.label}
              </div>
            </div>
          );
        })}
      </div>

      {currentState === 'answered' && verdict && (
        <div className="mt-3 pt-3 border-t border-gray-800/80 flex items-center justify-between text-xs font-mono px-1">
          <span className="text-gray-400">GROUNDING VERIFICATION:</span>
          {verdict.trim().toUpperCase() === 'ANSWERABLE' ? (
            <span className="px-2.5 py-0.5 rounded bg-emerald-950/80 text-emerald-400 border border-emerald-500/40 font-semibold tracking-wider">
              ● GROUNDED
            </span>
          ) : (
            <span className="px-2.5 py-0.5 rounded bg-blue-950/80 text-cyan-300 border border-cyan-500/40 font-semibold tracking-wider">
              ● NO RELIABLE ANSWER
            </span>
          )}
        </div>
      )}
    </div>
  );
};
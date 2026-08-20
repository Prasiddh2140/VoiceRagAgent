import React from 'react';
import { languageName } from '../types/rag';

export const TranscriptPanel: React.FC<{
  transcript?: string;
  language?: string;
}> = ({ transcript, language }) => {
  if (!transcript) return null;

  return (
    <div className="w-full bg-gray-950/70 border border-gray-800/80 rounded-xl p-4 sm:p-5 mt-4">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-mono tracking-widest uppercase text-gray-400 font-semibold">
          YOU SAID
        </span>
        {language && (
          <span className="px-2 py-0.5 text-[10px] font-mono font-bold tracking-wider rounded bg-cyan-950/60 text-cyan-300 border border-cyan-800/50 uppercase">
            DETECTED: {languageName(language)}
          </span>
        )}
      </div>
      <p className="text-gray-100 text-base sm:text-lg font-medium leading-relaxed font-sans">
        "{transcript}"
      </p>
    </div>
  );
};
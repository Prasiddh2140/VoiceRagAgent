import React from 'react';
import { languageName } from '../types/rag';

export const LanguageFlow: React.FC<{
  queryLanguage?: string;
  retrievalLanguage?: string;
}> = ({ queryLanguage, retrievalLanguage }) => {
  if (!queryLanguage && !retrievalLanguage) return null;

  const qLang = languageName(queryLanguage);
  const rLang = languageName(retrievalLanguage || queryLanguage);

  return (
    <div className="w-full bg-gray-900/30 border border-gray-800/60 rounded-lg p-3 my-3">
      <div className="text-[10px] font-mono text-gray-500 uppercase tracking-wider mb-2 text-center sm:text-left">
        CROSS-LINGUAL RETRIEVAL PATHWAY
      </div>
      <div className="flex items-center justify-center sm:justify-start gap-3 text-xs font-mono">
        <div className="px-3 py-1 rounded bg-black/60 border border-gray-800 text-gray-300 font-bold">
          {qLang}
        </div>
        <div className="flex items-center text-cyan-400 gap-1 text-[11px]">
          <span className="h-[1px] w-4 bg-cyan-500/40" />
          <span>RETRIEVAL</span>
          <span className="h-[1px] w-4 bg-cyan-500/40" />
          <span>→</span>
        </div>
        <div className="px-3 py-1 rounded bg-black/60 border border-cyan-900/50 text-cyan-300 font-bold">
          {rLang}
        </div>
      </div>
    </div>
  );
};
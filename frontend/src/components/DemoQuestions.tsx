import React from 'react';

interface DemoQuestionItem {
  query: string;
  lang: string;
  expected: 'ANSWERABLE' | 'UNANSWERABLE';
  note?: string;
}

const DEMO_ITEMS: DemoQuestionItem[] = [
  { query: 'एक मध्यस्थ कौन होता है?', lang: 'Hindi', expected: 'ANSWERABLE' },
  { query: 'What disease causes muscle atrophy?', lang: 'English', expected: 'ANSWERABLE' },
  { query: 'जून में एम्स्टर्डम का औसत तापमान कितना होता है?', lang: 'Hindi', expected: 'ANSWERABLE' },
  { query: 'मध्यस्थ भनेको के हो?', lang: 'Nepali', expected: 'ANSWERABLE', note: 'Cross-language → Hindi evidence' },
  { query: 'What is the prime rate today?', lang: 'English', expected: 'ANSWERABLE' },
  { query: 'What is the capital of France?', lang: 'English', expected: 'UNANSWERABLE' },
  { query: 'Hello', lang: 'English', expected: 'UNANSWERABLE' },
  { query: 'आर्टिफिशियल इंटेलिजेंस क्या है?', lang: 'Hindi', expected: 'UNANSWERABLE' },
];

export const DemoQuestions: React.FC<{ onSelectQuestion: (q: string) => void }> = ({
  onSelectQuestion,
}) => {
  return (
    <div className="w-full mt-10">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-mono tracking-widest uppercase text-gray-400 font-bold">
          TRY A QUESTION (VERIFIED PRODUCTION BENCHMARK)
        </h3>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {DEMO_ITEMS.map((item, idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => onSelectQuestion(item.query)}
            className="text-left p-3.5 rounded-xl bg-gray-950/60 border border-gray-800/80 hover:border-cyan-500/50 hover:bg-gray-900/60 transition-all group flex flex-col justify-between"
          >
            <div className="text-xs text-gray-200 font-medium group-hover:text-cyan-300 line-clamp-2">
              "{item.query}"
            </div>

            <div className="flex items-center justify-between mt-3 pt-2 border-t border-gray-900 text-[10px] font-mono">
              <span className="text-gray-400">{item.lang}</span>
              {item.expected === 'ANSWERABLE' ? (
                <span className="text-emerald-400/90 font-medium">GROUNDED</span>
              ) : (
                <span className="text-cyan-400/80 font-medium">EVIDENCE NOT FOUND</span>
              )}
            </div>
            {item.note && (
              <div className="text-[9px] font-mono text-cyan-400/70 mt-1">
                ↳ {item.note}
              </div>
            )}
          </button>
        ))}
      </div>
    </div>
  );
};
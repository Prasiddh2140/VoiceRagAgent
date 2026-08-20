import React from 'react';

export const Footer: React.FC = () => {
  return (
    <footer className="border-t border-gray-900 bg-black py-8 px-6 text-xs font-mono text-gray-500">
      <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4">
        <div>
          <span className="text-gray-300 font-bold">PRASIDDH</span> · VOICE RAG AGENT
        </div>
        <div className="text-gray-400">
          REAL BACKEND · SARVAM REALTIME STT
        </div>
      </div>
    </footer>
  );
};
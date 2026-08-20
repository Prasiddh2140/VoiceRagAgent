import React from 'react';
import type { HealthStatus } from '../types/rag';

export const Navbar: React.FC<{ health: HealthStatus }> = ({ health }) => {
  return (
    <nav className="sticky top-0 z-50 backdrop-blur-md bg-black/70 border-b border-gray-800/80 px-6 py-3.5">
      <div className="max-w-7xl mx-auto flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center font-bold text-black text-sm tracking-tighter">
            PR
          </div>
          <span className="font-bold text-white tracking-widest text-base font-mono">
            PRASIDDH
          </span>
        </div>

        <div className="hidden md:flex items-center gap-8 text-xs font-mono text-gray-400">
          <a href="#rag-console" className="hover:text-cyan-400 transition-colors">AGENT</a>
          <a href="#how-it-works" className="hover:text-cyan-400 transition-colors">HOW IT WORKS</a>
          <a href="#about-prasiddh" className="hover:text-cyan-400 transition-colors">ABOUT</a>
        </div>

        <div className="flex items-center gap-2 px-3 py-1 rounded-md border border-gray-800 bg-gray-950/80 text-xs font-mono">
          <span
            className={`w-2 h-2 rounded-full ${
              health.status === 'online'
                ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]'
                : health.status === 'checking'
                ? 'bg-yellow-400 animate-pulse'
                : 'bg-red-500'
            }`}
          />
          <span className={health.status === 'online' ? 'text-emerald-400' : 'text-gray-400'}>
            {health.status === 'online' ? 'SYSTEM ONLINE' : health.status === 'checking' ? 'SYNCING...' : 'DISCONNECTED'}
          </span>
        </div>
      </div>
    </nav>
  );
};
import React from 'react';
import type { RagState } from '../types/rag';

interface VoiceInputProps {
  state: RagState;
  onStartRecord: () => void;
  onStopRecord: () => void;
  onSendText: (query: string) => void;
  currentInput: string;
  setCurrentInput: (val: string) => void;
  errorMessage?: string | null;
}

export const VoiceInput: React.FC<VoiceInputProps> = ({
  state,
  onStartRecord,
  onStopRecord,
  onSendText,
  currentInput,
  setCurrentInput,
  errorMessage,
}) => {
  const isListening = state === 'listening';
  const isProcessing = ['transcribing', 'retrieving', 'grounding'].includes(state);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentInput.trim() || isProcessing || isListening) return;
    onSendText(currentInput.trim());
  };

  return (
    <div className="w-full bg-gray-900/40 border border-gray-800 rounded-2xl p-5 sm:p-6 backdrop-blur-md">
      {/* Central Microphone Action Area */}
      <div className="flex flex-col items-center justify-center py-6 border-b border-gray-800/80">
        <button
          type="button"
          onClick={isListening ? onStopRecord : onStartRecord}
          disabled={isProcessing}
          aria-label={isListening ? 'Stop listening' : 'Start voice recording'}
          className={`relative group w-24 h-24 rounded-full flex items-center justify-center transition-all duration-300 ${
            isListening
              ? 'bg-red-500/20 border-2 border-red-500 shadow-[0_0_30px_rgba(239,68,68,0.5)] scale-105'
              : isProcessing
              ? 'bg-cyan-500/10 border border-cyan-500/40 opacity-70 cursor-wait'
              : 'bg-gradient-to-b from-gray-800 to-gray-900 border border-cyan-500/30 hover:border-cyan-400 hover:shadow-[0_0_25px_rgba(0,240,255,0.3)]'
          }`}
        >
          {/* Reactive Waveform Rings */}
          {isListening && (
            <>
              <span className="absolute inset-0 rounded-full border border-red-500/60 animate-ping" />
              <span className="absolute -inset-2 rounded-full border border-red-400/30 animate-pulse" />
            </>
          )}

          <svg
            className={`w-9 h-9 transition-colors ${
              isListening ? 'text-red-400' : isProcessing ? 'text-cyan-400 animate-spin' : 'text-gray-200 group-hover:text-cyan-300'
            }`}
            fill="none"
            viewBox="0 0 24 24"
            stroke="currentColor"
          >
            {isProcessing ? (
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
              />
            ) : (
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.8}
                d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z"
              />
            )}
          </svg>
        </button>

        <div className="mt-4 text-center">
          <span className="text-xs font-mono font-bold tracking-widest uppercase text-gray-300">
            {isListening
              ? 'LISTENING... TAP TO FINISH'
              : isProcessing
              ? 'PROCESSING INFERENCE...'
              : state === 'error'
              ? 'ERROR — TRY AGAIN'
              : 'VOICE MODE: READY'}
          </span>
          <p className="text-xs text-gray-500 mt-0.5">
            Click to speak in any supported Indic or English dialect
          </p>
        </div>
      </div>

      {/* Typed Input Area */}
      <form onSubmit={handleSubmit} className="mt-5 flex gap-2">
        <div className="relative flex-1">
          <input
            type="text"
            value={currentInput}
            onChange={(e) => setCurrentInput(e.target.value)}
            placeholder="Or type a question in Hindi, English, Nepali, etc..."
            disabled={isListening || isProcessing}
            className="w-full bg-black/60 border border-gray-800 rounded-lg px-4 py-3 text-sm text-gray-100 placeholder-gray-500 focus:outline-none focus:border-cyan-500 font-mono transition-colors"
          />
        </div>
        <button
          type="submit"
          disabled={!currentInput.trim() || isListening || isProcessing}
          className="px-5 py-3 rounded-lg bg-gray-800 hover:bg-cyan-500 hover:text-black text-gray-200 font-mono text-xs font-bold transition-all disabled:opacity-40 disabled:hover:bg-gray-800 disabled:hover:text-gray-200"
        >
          SEND
        </button>
      </form>

      {/* Error Alert */}
      {errorMessage && (
        <div className="mt-3 p-3 rounded-lg bg-red-950/40 border border-red-800/60 text-red-300 text-xs font-mono flex items-center gap-2">
          <svg className="w-4 h-4 text-red-400 shrink-0" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
          </svg>
          {errorMessage}
        </div>
      )}
    </div>
  );
};
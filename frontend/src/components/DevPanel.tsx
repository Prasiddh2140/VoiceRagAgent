import React, { useState } from 'react';

interface DevPanelProps {
  dataSource: 'real' | 'mock';
  onDataSourceChange: (mode: 'real' | 'mock') => void;
  scenario: string;
  onScenarioChange: (scenario: string) => void;
}

const SCENARIO_OPTIONS: { value: string; label: string }[] = [
  { value: 'english', label: 'English · answerable' },
  { value: 'hindi', label: 'Hindi · multilingual' },
  { value: 'crosslang', label: 'Hindi voice → Tamil sources' },
  { value: 'refusal', label: 'Refusal · unanswerable' },
  { value: 'error', label: 'Simulated failure' },
];

/** Developer / demo control (subtle, test-only, never part of the product
    flow). Mock scenarios are DEV ONLY and clearly labeled; the normal
    interface always uses the real backend. */
export const DevPanel: React.FC<DevPanelProps> = ({
  dataSource,
  onDataSourceChange,
  scenario,
  onScenarioChange,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-8 flex flex-col items-center gap-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls="devPanel"
        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono text-[10px] tracking-[0.2em] transition-colors ${
          open
            ? 'border-cyan-500/40 text-cyan-400'
            : 'border-gray-800 text-gray-600 hover:text-gray-400 hover:border-gray-600'
        }`}
      >
        <span aria-hidden="true">◈</span> DEV
      </button>

      {open && (
        <div
          id="devPanel"
          className="flex flex-wrap items-center justify-center gap-3 rounded-lg border border-dashed border-gray-700/70 bg-gray-950/50 px-4 py-3"
        >
          <label className="text-[10px] font-mono tracking-[0.18em] text-gray-500">
            DATA SOURCE
            <select
              value={dataSource}
              onChange={(e) => onDataSourceChange(e.target.value as 'real' | 'mock')}
              className="mt-1 block min-w-[220px] rounded-md border border-gray-800 bg-gray-900 px-2 py-1.5 text-xs font-mono text-gray-300 focus:border-cyan-500 focus:outline-none"
            >
              <option value="real">REAL BACKEND (live)</option>
              <option value="mock">MOCK SCENARIOS (DEV ONLY)</option>
            </select>
          </label>

          <label className="text-[10px] font-mono tracking-[0.18em] text-gray-500">
            DEMO SCENARIO
            <select
              value={scenario}
              disabled={dataSource !== 'mock'}
              onChange={(e) => onScenarioChange(e.target.value)}
              className="mt-1 block min-w-[220px] rounded-md border border-gray-800 bg-gray-900 px-2 py-1.5 text-xs font-mono text-gray-300 focus:border-cyan-500 focus:outline-none disabled:opacity-50"
            >
              {SCENARIO_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      )}
    </div>
  );
};
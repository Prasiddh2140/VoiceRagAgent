import React from 'react';
import type { RagResponse, RagState } from '../types/rag';
import { StatePipeline } from './StatePipeline';
import { VoiceInput } from './VoiceInput';
import { TranscriptPanel } from './TranscriptPanel';
import { LanguageFlow } from './LanguageFlow';
import { AnswerPanel } from './AnswerPanel';
import { EvidencePanel } from './EvidencePanel';
import { PerformancePanel } from './PerformancePanel';
import { DemoQuestions } from './DemoQuestions';
import { DevPanel } from './DevPanel';

interface RagConsoleProps {
  state: RagState;
  ragData: RagResponse | null;
  errorMessage: string | null;
  currentInput: string;
  setCurrentInput: (val: string) => void;
  onStartRecord: () => void;
  onStopRecord: () => void;
  onSendText: (query: string) => void;
  onSelectQuestion: (q: string) => void;
  dataSource: 'real' | 'mock';
  onDataSourceChange: (mode: 'real' | 'mock') => void;
  scenario: string;
  onScenarioChange: (scenario: string) => void;
}

export const RagConsole: React.FC<RagConsoleProps> = ({
  state,
  ragData,
  errorMessage,
  currentInput,
  setCurrentInput,
  onStartRecord,
  onStopRecord,
  onSendText,
  onSelectQuestion,
  dataSource,
  onDataSourceChange,
  scenario,
  onScenarioChange,
}) => {
  return (
    <section id="rag-console" className="max-w-5xl mx-auto px-6 py-8">
      <div className="text-center mb-6">
        <span className="text-xs font-mono tracking-widest text-cyan-400 uppercase font-bold">
          INTERACTIVE COMMAND CONSOLE
        </span>
        <h2 className="text-2xl sm:text-3xl font-bold text-white tracking-tight mt-1">
          VOICE RAG AGENT
        </h2>
        <p className="text-xs sm:text-sm text-gray-400 font-mono mt-1">
          Ask your question in any supported language
        </p>
      </div>

      <StatePipeline currentState={state} verdict={ragData?.verdict} />

      <VoiceInput
        state={state}
        onStartRecord={onStartRecord}
        onStopRecord={onStopRecord}
        onSendText={onSendText}
        currentInput={currentInput}
        setCurrentInput={setCurrentInput}
        errorMessage={errorMessage}
      />

      {ragData && (
        <div className="space-y-4">
          <TranscriptPanel
            transcript={ragData.transcript}
            language={ragData.language}
          />

          <LanguageFlow
            queryLanguage={ragData.language}
            retrievalLanguage={ragData.retrieval_language}
          />

          <AnswerPanel
            verdict={ragData.verdict}
            answer={ragData.answer}
            refusal={ragData.refusal}
          />

          <EvidencePanel citations={ragData.citations} />

          <PerformancePanel
            latency={ragData.latency}
            speculation={ragData.speculation}
          />
        </div>
      )}

      <DemoQuestions onSelectQuestion={onSelectQuestion} />

      <DevPanel
        dataSource={dataSource}
        onDataSourceChange={onDataSourceChange}
        scenario={scenario}
        onScenarioChange={onScenarioChange}
      />
    </section>
  );
};
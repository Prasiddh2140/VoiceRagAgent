import React, { useState, useEffect, useRef, useCallback } from 'react';
import type { RagState, RagResponse, HealthStatus } from './types/rag';
import { checkHealth, submitQuery, submitVoiceStream } from './services/ragClient';
import { startCapture, type CaptureHandle } from './services/audioRecorder';
import { MockRagProvider } from './services/mockRag';
import { Navbar } from './components/Navbar';
import { Hero3D } from './components/Hero3D';
import { RagConsole } from './components/RagConsole';
import { HowItWorks, AboutPrasiddh } from './components/HowItWorks';
import { Footer } from './components/Footer';

const PROCESSING_STATES: RagState[] = ['transcribing', 'retrieving', 'grounding'];

function errorMessageOf(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback;
}

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthStatus>({ status: 'checking' });
  const [state, setState] = useState<RagState>('idle');
  const [inputVal, setInputVal] = useState<string>('');
  const [ragData, setRagData] = useState<RagResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [dataSource, setDataSource] = useState<'real' | 'mock'>('real');
  const [scenario, setScenario] = useState<string>('english');

  const captureRef = useRef<CaptureHandle | null>(null);
  const pendingRef = useRef(false);
  const mockRunIdRef = useRef(0);

  // Poll backend health status
  useEffect(() => {
    let isMounted = true;
    const poll = async () => {
      const res = await checkHealth();
      if (isMounted) setHealth(res);
    };
    poll();
    const interval = setInterval(poll, 15000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  const handleDataSourceChange = useCallback((mode: 'real' | 'mock') => {
    mockRunIdRef.current++;
    captureRef.current = null;
    pendingRef.current = false;
    setDataSource(mode);
    setState('idle');
    setRagData(null);
    setErrorMessage(null);
  }, []);

  const handleScenarioChange = useCallback((s: string) => {
    setScenario(s);
    setState('idle');
    setRagData(null);
    setErrorMessage(null);
  }, []);

  /* ---------------- voice (real mic -> /voice/stream) ---------------- */

  const handleStartRecording = useCallback(async () => {
    if (dataSource !== 'real') {
      // Mock dev mode: run the selected scenario through the same UI flow.
      const runId = ++mockRunIdRef.current;
      setErrorMessage(null);
      setRagData(null);
      try {
        const response = await MockRagProvider.run(scenario, (phase) => {
          if (mockRunIdRef.current === runId) setState(phase);
        });
        if (mockRunIdRef.current !== runId) return;
        setRagData(response);
        setState('answered');
      } catch (err) {
        if (mockRunIdRef.current !== runId) return;
        setState('error');
        setErrorMessage(errorMessageOf(err, 'Mock scenario failed.'));
      }
      return;
    }

    // Real mode: second click while permission is pending cancels capture.
    if (pendingRef.current) {
      pendingRef.current = false;
      setState('idle');
      return;
    }
    if (captureRef.current) return;

    setErrorMessage(null);
    setRagData(null);
    pendingRef.current = true;
    setState('listening');
    try {
      const handle = await startCapture();
      if (!pendingRef.current) {
        // Cancel was requested while getUserMedia was pending.
        await handle.stop().catch(() => null);
        setState('idle');
        return;
      }
      pendingRef.current = false;
      captureRef.current = handle;
    } catch (err) {
      pendingRef.current = false;
      setState('error');
      setErrorMessage(errorMessageOf(err, 'Microphone access was denied or audio context failed.'));
    }
  }, [dataSource, scenario]);

  const handleStopRecording = useCallback(async () => {
    if (dataSource !== 'real') {
      // Mock dev mode: no live capture; tapping again resets the flow.
      mockRunIdRef.current++;
      setState('idle');
      setRagData(null);
      return;
    }

    const handle = captureRef.current;
    if (!handle) {
      // Cancel while getUserMedia is still pending.
      pendingRef.current = false;
      setState('idle');
      return;
    }
    captureRef.current = null;

    setState('transcribing');
    try {
      const pcmBlob = await handle.stop();

      setState('retrieving');
      const response = await submitVoiceStream(pcmBlob);

      setState('grounding');
      setRagData(response);
      setState('answered');
    } catch (err) {
      setState('error');
      setErrorMessage(errorMessageOf(err, 'Voice streaming request to real backend failed.'));
    }
  }, [dataSource]);

  /* ---------------- typed (/query) ---------------- */

  const handleSendText = useCallback(
    async (text: string) => {
      if (dataSource !== 'real') {
        const runId = ++mockRunIdRef.current;
        setErrorMessage(null);
        setRagData(null);
        try {
          const response = await MockRagProvider.run(scenario, (phase) => {
            if (mockRunIdRef.current === runId) setState(phase);
          }, { typed: text });
          if (mockRunIdRef.current !== runId) return;
          setRagData(response);
          setState('answered');
        } catch (err) {
          if (mockRunIdRef.current !== runId) return;
          setState('error');
          setErrorMessage(errorMessageOf(err, 'Mock scenario failed.'));
        }
        return;
      }

      setErrorMessage(null);
      setRagData(null);
      setState('retrieving');
      try {
        const response = await submitQuery(text);
        setRagData(response);
        setState('answered');
      } catch (err) {
        setState('error');
        setErrorMessage(errorMessageOf(err, 'Failed to query the live RAG backend.'));
      }
    },
    [dataSource, scenario],
  );

  const handleSelectQuestion = useCallback((q: string) => {
    setInputVal(q);
  }, []);

  return (
    <div className="min-h-screen bg-[#07080a] text-gray-100 flex flex-col font-sans selection:bg-cyan-500 selection:text-black">
      <div className="app-grid" aria-hidden="true" />
      <div className="app-vignette" aria-hidden="true" />
      <div className="app-scanlines" aria-hidden="true" />

      <Navbar health={health} />

      <main className="flex-1 relative">
        {/* 3D Interactive Hero */}
        <Hero3D
          isListening={state === 'listening'}
          isProcessing={PROCESSING_STATES.includes(state)}
        />

        {/* Main RAG Agent Console */}
        <RagConsole
          state={state}
          ragData={ragData}
          errorMessage={errorMessage}
          currentInput={inputVal}
          setCurrentInput={setInputVal}
          onStartRecord={handleStartRecording}
          onStopRecord={handleStopRecording}
          onSendText={handleSendText}
          onSelectQuestion={handleSelectQuestion}
          dataSource={dataSource}
          onDataSourceChange={handleDataSourceChange}
          scenario={scenario}
          onScenarioChange={handleScenarioChange}
        />

        <HowItWorks />
        <AboutPrasiddh />
      </main>

      <Footer />
    </div>
  );
};

export default App;
import React, { useRef, useMemo, Component, type ReactNode } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import * as THREE from 'three';

interface SphereProps {
  isListening: boolean;
  isProcessing: boolean;
}

const KnowledgeFieldSphere: React.FC<SphereProps> = ({ isListening, isProcessing }) => {
  const pointsRef = useRef<THREE.Points>(null!);
  const count = 2400;

  const [positions, baseColors] = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = 2.2 + (Math.random() - 0.5) * 0.4;

      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);

      // Deep cyan/blue with occasional violet highlights
      const isViolet = Math.random() > 0.85;
      col[i * 3] = isViolet ? 0.54 : 0.0;
      col[i * 3 + 1] = isViolet ? 0.36 : 0.94;
      col[i * 3 + 2] = 1.0;
    }
    return [pos, col];
  }, []);

  useFrame(({ clock, pointer }) => {
    const t = clock.getElapsedTime();
    if (!pointsRef.current) return;

    const baseSpeed = isProcessing ? 0.8 : isListening ? 0.4 : 0.15;
    pointsRef.current.rotation.y = t * baseSpeed + pointer.x * 0.3;
    pointsRef.current.rotation.x = Math.sin(t * 0.2) * 0.1 - pointer.y * 0.3;

    const scaleFactor = isListening
      ? 1 + Math.sin(t * 8) * 0.05
      : isProcessing
      ? 1 + Math.sin(t * 14) * 0.08
      : 1;
    pointsRef.current.scale.set(scaleFactor, scaleFactor, scaleFactor);
  });

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-color" args={[baseColors, 3]} />
      </bufferGeometry>
      <pointsMaterial
        size={0.035}
        vertexColors
        transparent
        opacity={0.8}
        blending={THREE.AdditiveBlending}
      />
    </points>
  );
};

/** Graceful fallback if WebGL cannot initialize (no blank page). */
class SceneErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return (
        <div className="w-full h-full flex items-center justify-center">
          <div className="w-64 h-64 rounded-full border border-cyan-500/20 bg-gradient-to-br from-cyan-500/10 to-violet-500/10 animate-pulse" />
        </div>
      );
    }
    return this.props.children;
  }
}

export const Hero3D: React.FC<{ isListening: boolean; isProcessing: boolean }> = ({
  isListening,
  isProcessing,
}) => {
  return (
    <div className="relative w-full h-[480px] md:h-[560px] flex items-center justify-center overflow-hidden">
      {/* Three.js Canvas with fallback */}
      <div className="absolute inset-0 z-0 pointer-events-none">
        <SceneErrorBoundary>
          <Canvas
            camera={{ position: [0, 0, 5], fov: 45 }}
            gl={{ antialias: true, alpha: true }}
            fallback={
              <div className="w-full h-full flex items-center justify-center">
                <div className="w-64 h-64 rounded-full border border-cyan-500/20 bg-gradient-to-br from-cyan-500/10 to-violet-500/10 animate-pulse" />
              </div>
            }
          >
            <KnowledgeFieldSphere isListening={isListening} isProcessing={isProcessing} />
          </Canvas>
        </SceneErrorBoundary>
      </div>

      {/* Hero Content Overlay */}
      <div className="relative z-10 max-w-4xl mx-auto px-6 text-center select-none">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-cyan-500/30 bg-cyan-950/40 text-cyan-400 text-xs font-mono tracking-widest uppercase mb-4 shadow-[0_0_15px_rgba(0,240,255,0.15)]">
          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
          Neural Evidence Retrieval System
        </div>

        <h1 className="text-4xl sm:text-6xl font-extrabold tracking-tight text-white mb-4">
          <span className="block text-gray-400 text-lg sm:text-xl font-mono tracking-widest font-normal mb-2">
            PRASIDDH
          </span>
          Prasiddh Welcomes you, test the RAG agent
        </h1>

        <p className="text-gray-400 text-sm sm:text-base max-w-2xl mx-auto leading-relaxed mb-8">
          Ask a question by voice or text. Prasiddh transcribes, retrieves evidence, and answers only when the available corpus supports it.
        </p>

        <div className="flex flex-wrap items-center justify-center gap-4">
          <a
            href="#rag-console"
            className="px-6 py-3 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-black font-semibold text-sm transition-all shadow-[0_0_20px_rgba(0,240,255,0.3)] hover:shadow-[0_0_25px_rgba(0,240,255,0.5)] cursor-pointer"
          >
            TEST THE RAG AGENT
          </a>
          <a
            href="#how-it-works"
            className="px-6 py-3 rounded-lg border border-gray-700 bg-gray-900/60 hover:bg-gray-800 text-gray-300 font-medium text-sm transition-all hover:border-gray-600"
          >
            HOW IT WORKS
          </a>
        </div>
      </div>
    </div>
  );
};
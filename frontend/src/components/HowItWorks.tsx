import React from 'react';

export const HowItWorks: React.FC = () => {
  const steps = [
    { num: '01', title: 'VOICE', desc: "Sarvam's realtime speech model captures raw multilingual acoustics." },
    { num: '02', title: 'TRANSCRIBE', desc: 'Speech is converted into multilingual text tokens with live confidence.' },
    { num: '03', title: 'RETRIEVE', desc: 'Relevant passages are retrieved from the 139k corpus with GPU dense retrieval.' },
    { num: '04', title: 'GROUND', desc: 'Evidence verifier calculates support scores and guarantees strict factual bounds.' },
    { num: '05', title: 'ANSWER', desc: 'Answers are generated only when evidence is sufficient, refusing ungrounded claims.' },
  ];

  return (
    <section id="how-it-works" className="py-16 border-t border-gray-900">
      <div className="max-w-6xl mx-auto px-6">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <span className="text-xs font-mono tracking-widest text-cyan-400 uppercase font-bold">
            ARCHITECTURE PIPELINE
          </span>
          <h2 className="text-3xl font-bold text-white tracking-tight mt-2 mb-4">
            HOW DOES IT WORK?
          </h2>
          <p className="text-sm sm:text-base text-gray-400 font-sans leading-relaxed">
            Voice is transcribed by Sarvam's realtime speech model, knowledge is retrieved with GPU dense retrieval, answers are grounded in evidence and verified before they are spoken.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
          {steps.map((s, idx) => (
            <div
              key={s.num}
              className="relative p-5 rounded-xl bg-gray-950/70 border border-gray-800/80 flex flex-col justify-between"
            >
              <div>
                <div className="text-xs font-mono font-bold text-cyan-400 mb-2">{s.num}</div>
                <h4 className="text-base font-bold text-white mb-2">{s.title}</h4>
                <p className="text-xs text-gray-400 leading-relaxed font-sans">{s.desc}</p>
              </div>
              {idx < steps.length - 1 && (
                <div className="hidden md:block absolute -right-2.5 top-1/2 -translate-y-1/2 text-gray-700 font-mono text-sm z-10">
                  →
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

export const AboutPrasiddh: React.FC = () => {
  return (
    <section id="about-prasiddh" className="py-16 border-t border-gray-900 bg-black/40">
      <div className="max-w-6xl mx-auto px-6">
        <div className="p-8 rounded-2xl bg-gradient-to-br from-gray-950 to-gray-900 border border-gray-800">
          <div className="max-w-3xl">
            <span className="text-xs font-mono tracking-widest text-cyan-400 uppercase font-bold">
              DEVELOPER & ENGINE
            </span>
            <h2 className="text-2xl sm:text-3xl font-bold text-white tracking-tight mt-2 mb-4">
              ABOUT PRASIDDH
            </h2>
            <p className="text-gray-300 text-sm sm:text-base leading-relaxed mb-6 font-sans">
              Prasiddh is the developer of this website who built the voice-enabled multilingual retrieval-augmented agent over a 139,000-passage Indic-language corpus.
            </p>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 pt-4 border-t border-gray-800/80 text-xs font-mono">
              <div className="p-3 rounded-lg bg-black/60 border border-gray-800">
                <div className="text-gray-500">CORPUS SIZE</div>
                <div className="text-cyan-300 font-bold mt-1">139,000 PASSAGES</div>
              </div>
              <div className="p-3 rounded-lg bg-black/60 border border-gray-800">
                <div className="text-gray-500">LANGUAGES</div>
                <div className="text-cyan-300 font-bold mt-1">14 INDIC + ENGLISH</div>
              </div>
              <div className="p-3 rounded-lg bg-black/60 border border-gray-800">
                <div className="text-gray-500">STT ENGINE</div>
                <div className="text-cyan-300 font-bold mt-1">SARVAM REALTIME STT</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
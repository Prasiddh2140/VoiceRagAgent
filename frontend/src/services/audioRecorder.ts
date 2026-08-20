/* 16 kHz mono PCM16 real-time audio capture (browser microphone).

   This is a faithful port of the Chromium-tested capture path:
     - suspended AudioContext is resumed before recording starts
     - the returned handle's stop() protects against empty capture
     - getUserMedia permission failures surface as typed errors
   The capture is cancellable: App keeps a "pending" flag so a second
   mic press while getUserMedia is in flight stops the handle as soon
   as it resolves. */

export interface CaptureHandle {
  stop(): Promise<Blob>;
}

export interface CaptureError extends Error {
  code?: string;
}

export const SAMPLE_RATE = 16000;

function errorOf(message: string, code?: string): CaptureError {
  const err: CaptureError = new Error(message);
  err.code = code;
  return err;
}

/* ---------- PCM16 helpers ---------- */

function resample(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = toRate / fromRate;
  const outLen = Math.max(1, Math.round(input.length * ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i / ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const frac = pos - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

function encodePcm16(f32: Float32Array): Blob {
  const out = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const s = Math.max(-1, Math.min(1, f32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return new Blob([out.buffer], { type: 'application/octet-stream' });
}

/* ---------- capture ---------- */

export async function startCapture(): Promise<CaptureHandle> {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw errorOf('Microphone capture is not supported in this browser.', 'MIC_UNSUPPORTED');
  }

  let stream: MediaStream | null = null;
  let ctx: AudioContext | null = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    ctx = new AudioCtx();

    // Chromium can create a suspended AudioContext until user gesture; resume it.
    if (ctx.state === 'suspended' && ctx.resume) {
      await ctx.resume().catch(() => null);
    }

    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(4096, 1, 1);
    const chunks: Float32Array[] = [];
    const sampleRate = ctx.sampleRate || 48000;

    node.onaudioprocess = (e: AudioProcessingEvent) => {
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    src.connect(node);
    node.connect(ctx.destination);

    return {
      stop: async () => {
        try {
          node.disconnect();
          src.disconnect();
          stream?.getTracks().forEach((t) => t.stop());
          if (ctx && ctx.state !== 'closed') {
            await ctx.close();
          }

          const total = chunks.reduce((acc, c) => acc + c.length, 0);
          if (total === 0) {
            throw errorOf(
              'No audio was captured. The microphone may be silent or the browser blocked audio capture.',
              'MIC_NO_AUDIO',
            );
          }
          const all = new Float32Array(total);
          let off = 0;
          for (const c of chunks) {
            all.set(c, off);
            off += c.length;
          }
          return encodePcm16(resample(all, sampleRate, SAMPLE_RATE));
        } catch (err) {
          if (err && (err as CaptureError).code) throw err;
          throw errorOf('Microphone capture failed.', 'MIC_CAPTURE');
        }
      },
    };
  } catch (err) {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    if (ctx && ctx.state !== 'closed') {
      await ctx.close().catch(() => null);
    }
    if (err && (err as CaptureError).code) throw err;
    throw errorOf('Microphone access was denied or unavailable.', 'MIC_PERMISSION');
  }
}
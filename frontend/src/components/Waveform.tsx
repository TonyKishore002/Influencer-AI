import React, { useEffect, useRef } from "react";
import type { VoiceState } from "../types/staincy";

interface WaveformProps {
  voiceState: VoiceState;
  audioLevel: number;
  spectrumBars: number[];
}

export const Waveform: React.FC<WaveformProps> = ({ voiceState, audioLevel, spectrumBars }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 240;
    const height = canvas.clientHeight || 28;
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const barCount = 24;
    const gap = 3;
    const barWidth = Math.max(2, (width - gap * (barCount - 1)) / barCount);
    const midY = height / 2;

    const isActiveAudio = voiceState === "LISTENING" || voiceState === "SPEAKING";
    const isProcessing =
      voiceState === "TRANSCRIBING" || voiceState === "THINKING" || voiceState === "RESPONDING";

    for (let i = 0; i < barCount; i += 1) {
      let amplitude = 0.04;
      if (isActiveAudio) {
        const sample = spectrumBars[i] ?? audioLevel;
        amplitude = Math.max(0.08, Math.min(1, sample));
      } else if (isProcessing) {
        // Subtle calm bar level reflecting processing state without pretending to be mic energy
        amplitude = 0.14;
      }

      const barHeight = Math.max(2, amplitude * (height - 4));
      const x = i * (barWidth + gap);
      const y = midY - barHeight / 2;

      if (voiceState === "ERROR") {
        ctx.fillStyle = "rgba(248, 113, 113, 0.75)";
      } else if (voiceState === "LISTENING") {
        ctx.fillStyle = amplitude > 0.15 ? "rgba(34, 211, 238, 0.95)" : "rgba(34, 211, 238, 0.45)";
      } else if (voiceState === "SPEAKING") {
        ctx.fillStyle = "rgba(167, 139, 250, 0.9)";
      } else if (isProcessing) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.4)";
      } else if (voiceState === "INTERRUPTED") {
        ctx.fillStyle = "rgba(251, 191, 36, 0.6)";
      } else {
        ctx.fillStyle = "rgba(100, 116, 139, 0.35)";
      }

      ctx.beginPath();
      ctx.roundRect(x, y, barWidth, barHeight, 2);
      ctx.fill();
    }
  }, [voiceState, audioLevel, spectrumBars]);

  return (
    <canvas
      ref={canvasRef}
      aria-label={`Audio waveform (${voiceState})`}
      className="h-7 w-full block"
    />
  );
};

import { useCallback, useEffect, useRef, useState } from "react";
import type { StaincyApiClient } from "../api/client";
import type { VoiceState } from "../types/staincy";

interface UseVoiceControllerOptions {
  api: StaincyApiClient | null;
  conversationId: string | null;
  voiceState: VoiceState;
  microphoneEnabled: boolean;
  sendWs: (type: string, payload?: Record<string, unknown>) => void;
  onLocalError: (msg: string) => void;
}

export function useVoiceController({
  api,
  conversationId,
  voiceState,
  microphoneEnabled,
  sendWs,
  onLocalError,
}: UseVoiceControllerOptions) {
  const [audioLevel, setAudioLevel] = useState(0);
  const [spectrumBars, setSpectrumBars] = useState<number[]>(() => new Array(24).fill(0));
  const [isRecording, setIsRecording] = useState(false);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const playbackSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const speechDecayTimerRef = useRef<number | null>(null);

  const stopMeterLoop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    setAudioLevel(0);
    setSpectrumBars(new Array(24).fill(0));
  }, []);

  const startAnalyserMeter = useCallback(
    (analyser: AnalyserNode) => {
      const freqData = new Uint8Array(analyser.frequencyBinCount);
      const step = Math.max(1, Math.floor(freqData.length / 24));

      const tick = () => {
        analyser.getByteFrequencyData(freqData);
        const bars: number[] = [];
        let sum = 0;
        for (let i = 0; i < 24; i += 1) {
          const val = (freqData[i * step] || 0) / 255;
          const boosted = Math.min(1, val * 1.45);
          bars.push(boosted);
          sum += boosted;
        }
        const avg = sum / 24;
        setSpectrumBars(bars);
        setAudioLevel(avg);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    []
  );

  const startPushToTalk = useCallback(async () => {
    if (isRecording) return;
    if (!microphoneEnabled) {
      onLocalError("Microphone permission is disabled in Settings -> System.");
      return;
    }
    if (!api) {
      onLocalError("Backend API is not connected.");
      return;
    }

    try {
      if (navigator.mediaDevices?.getUserMedia) {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaStreamRef.current = stream;

        const audioCtx = new AudioContext();
        audioCtxRef.current = audioCtx;
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 128;
        analyser.smoothingTimeConstant = 0.6;
        source.connect(analyser);
        startAnalyserMeter(analyser);

        const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : "audio/webm";
        const recorder = new MediaRecorder(stream, { mimeType });
        chunksRef.current = [];
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunksRef.current.push(ev.data);
        };
        recorder.start(150);
        mediaRecorderRef.current = recorder;
        setIsRecording(true);
        sendWs("voice.client_state", { state: "LISTENING" });
        return;
      }

      // Fallback to backend sounddevice capture
      await api.startBackendListen(conversationId || undefined);
      setIsRecording(true);
    } catch (err) {
      stopMeterLoop();
      const msg = err instanceof Error ? err.message : "Failed to access microphone";
      onLocalError(msg);
      sendWs("voice.client_state", { state: "ERROR", error: msg });
    }
  }, [api, conversationId, isRecording, microphoneEnabled, onLocalError, sendWs, startAnalyserMeter, stopMeterLoop]);

  const stopPushToTalk = useCallback(async () => {
    if (!isRecording || !api) return;
    setIsRecording(false);

    const recorder = mediaRecorderRef.current;
    const stream = mediaStreamRef.current;
    if (recorder && stream) {
      await new Promise<void>((resolve) => {
        recorder.onstop = () => resolve();
        if (recorder.state !== "inactive") {
          recorder.stop();
        } else {
          resolve();
        }
      });
      stream.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
      mediaRecorderRef.current = null;
      stopMeterLoop();

      const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
      chunksRef.current = [];
      if (blob.size < 200) {
        sendWs("voice.client_state", { state: "IDLE" });
        return;
      }

      try {
        await api.transcribeAudioBlob(
          blob,
          "ptt.webm",
          conversationId || undefined,
          true
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Speech transcription failed";
        onLocalError(msg);
      }
      return;
    }

    try {
      await api.stopBackendListen(conversationId || undefined);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Voice capture failed";
      onLocalError(msg);
    }
  }, [api, conversationId, isRecording, onLocalError, sendWs, stopMeterLoop]);

  const speakViaClientSpeech = useCallback(
    (payload: { text: string; voice?: string; speed?: number; pitch?: number }) => {
      if (!("speechSynthesis" in window)) {
        sendWs("voice.client_state", { state: "ERROR", error: "Web Speech synthesis unavailable" });
        return;
      }
      window.speechSynthesis.cancel();
      if (speechDecayTimerRef.current !== null) {
        window.clearInterval(speechDecayTimerRef.current);
      }

      const utterance = new SpeechSynthesisUtterance(payload.text);
      utterance.rate = payload.speed ?? 1.0;
      utterance.pitch = payload.pitch ?? 1.0;

      const voices = window.speechSynthesis.getVoices();
      if (voices.length > 0) {
        const requested = (payload.voice || "").toLowerCase();
        const match =
          (requested && requested !== "auto-female"
            ? voices.find((v) => v.name.toLowerCase().includes(requested))
            : undefined) ||
          voices.find((v) => /zira|aria|jenny|female|samantha/i.test(v.name)) ||
          voices[0];
        if (match) utterance.voice = match;
      }

      let envelope = 0.0;
      utterance.onstart = () => {
        envelope = 0.55;
        sendWs("voice.client_state", { state: "SPEAKING" });
        speechDecayTimerRef.current = window.setInterval(() => {
          envelope = Math.max(0.06, envelope * 0.78);
          setAudioLevel(envelope);
          setSpectrumBars(
            Array.from({ length: 24 }, (_, idx) => {
              const bell = 1 - Math.abs(idx - 11.5) / 14;
              return Math.min(1, envelope * (0.45 + bell * 0.65));
            })
          );
        }, 70);
      };

      utterance.onboundary = () => {
        // Real utterance word/char boundary triggers natural speech energy burst
        envelope = 0.72;
      };

      const finish = (nextState: "IDLE" | "ERROR", errMsg?: string) => {
        if (speechDecayTimerRef.current !== null) {
          window.clearInterval(speechDecayTimerRef.current);
          speechDecayTimerRef.current = null;
        }
        setAudioLevel(0);
        setSpectrumBars(new Array(24).fill(0));
        sendWs("voice.client_state", errMsg ? { state: nextState, error: errMsg } : { state: nextState });
      };

      utterance.onend = () => finish("IDLE");
      utterance.onerror = (ev) => {
        if (ev.error === "interrupted" || ev.error === "canceled") {
          finish("IDLE");
        } else {
          finish("ERROR", `Speech error: ${ev.error}`);
        }
      };

      window.speechSynthesis.speak(utterance);
    },
    [sendWs]
  );

  const interruptAllVoice = useCallback(async () => {
    if (isRecording) {
      setIsRecording(false);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
      mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
      mediaRecorderRef.current = null;
      stopMeterLoop();
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    if (speechDecayTimerRef.current !== null) {
      window.clearInterval(speechDecayTimerRef.current);
      speechDecayTimerRef.current = null;
    }
    if (playbackSourceRef.current) {
      try {
        playbackSourceRef.current.stop();
      } catch {
        // Ignore
      }
      playbackSourceRef.current = null;
    }
    setAudioLevel(0);
    setSpectrumBars(new Array(24).fill(0));
    if (api) {
      await api.interruptVoice().catch(() => undefined);
    } else {
      sendWs("voice.interrupt", {});
    }
  }, [api, isRecording, sendWs, stopMeterLoop]);

  const applyBackendAudioLevel = useCallback(
    (level: number) => {
      if (isRecording) return;
      setAudioLevel(level);
      if (voiceState === "LISTENING" || voiceState === "SPEAKING") {
        setSpectrumBars(
          Array.from({ length: 24 }, (_, idx) => {
            const bell = 1 - Math.abs(idx - 11.5) / 14;
            return Math.min(1, level * (0.4 + bell * 0.75));
          })
        );
      } else if (level <= 0.01) {
        setSpectrumBars(new Array(24).fill(0));
      }
    },
    [isRecording, voiceState]
  );

  useEffect(() => {
    return () => {
      stopMeterLoop();
      if (speechDecayTimerRef.current !== null) {
        window.clearInterval(speechDecayTimerRef.current);
      }
    };
  }, [stopMeterLoop]);

  return {
    audioLevel,
    spectrumBars,
    isRecording,
    startPushToTalk,
    stopPushToTalk,
    speakViaClientSpeech,
    interruptAllVoice,
    applyBackendAudioLevel,
  };
}

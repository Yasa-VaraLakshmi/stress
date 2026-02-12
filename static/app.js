const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusText = document.getElementById("statusText");
const timerText = document.getElementById("timerText");
const waveform = document.getElementById("waveform");
const spectrogram = document.getElementById("spectrogram");

const stressLevel = document.getElementById("stressLevel");
const stressBar = document.getElementById("stressBar");
const stressConfidence = document.getElementById("stressConfidence");
const emotionValue = document.getElementById("emotionValue");
const emotionConfidence = document.getElementById("emotionConfidence");
const historyList = document.getElementById("historyList");

const uploadForm = document.getElementById("uploadForm");
const fileInput = document.getElementById("fileInput");
const uploadStatus = document.getElementById("uploadStatus");
const themeToggle = document.getElementById("themeToggle");
const statusLabel = document.getElementById("statusLabel");

const waveCtx = waveform.getContext("2d");
const specCtx = spectrogram.getContext("2d");

let audioCtx;
let processor;
let source;
let stream;
let analyser;
let socket;
let latestBuffer = new Float32Array(0);
let drawId;
let sessionHistory = [];
let timerId;
let startTimeMs = 0;
let recordedChunks = [];
let liveAnalysisCount = 0;

const TARGET_SAMPLE_RATE = 16000;
const MAX_HISTORY = 15;
const MAX_STOP_ANALYZE_SECONDS = 20;
const QUICK_STOP_ANALYZE_SECONDS = 4;
const ANALYZE_TIMEOUT_MS = 45000;

function statusToState(text) {
  const t = String(text || "").toLowerCase();
  if (t.includes("processing") || t.includes("analyz") || t.includes("refining") || t.includes("quick result")) {
    return "analyzing";
  }
  if (t.includes("live") || t.includes("record") || t.includes("starting")) {
    return "recording";
  }
  return "idle";
}

function setStatus(text) {
  const state = statusToState(text);
  statusText.setAttribute("data-live-state", state);
  if (statusLabel) {
    statusLabel.textContent = text;
  } else {
    statusText.textContent = text;
  }
}

function setTheme(theme) {
  const normalized = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", normalized);
  try {
    localStorage.setItem("theme", normalized);
  } catch (_err) {
    // Ignore storage errors (private mode, disabled storage).
  }
  if (themeToggle) {
    themeToggle.textContent = normalized === "dark" ? "Light" : "Dark";
  }
}

function initTheme() {
  let stored = null;
  try {
    stored = localStorage.getItem("theme");
  } catch (_err) {
    stored = null;
  }
  if (stored === "light" || stored === "dark") {
    setTheme(stored);
    return;
  }
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  setTheme(prefersDark ? "dark" : "light");
}

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const ss = String(totalSec % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function startTimer() {
  startTimeMs = Date.now();
  timerText.textContent = "00:00";
  timerId = setInterval(() => {
    timerText.textContent = formatDuration(Date.now() - startTimeMs);
  }, 250);
}

function stopTimer() {
  if (timerId) {
    clearInterval(timerId);
    timerId = undefined;
  }
}

function renderHistory() {
  if (!sessionHistory.length) {
    historyList.textContent = "No analysis yet";
    return;
  }
  historyList.innerHTML = sessionHistory
    .slice()
    .reverse()
    .map((item) => `${item.time} | stress=${item.stressLevel} (${item.stressPct}%) | emotion=${item.emotion} (${item.emotionPct}%)`)
    .join("<br>");
}

function pushHistory(data) {
  const item = {
    time: new Date().toLocaleTimeString(),
    stressLevel: data.stress_level,
    stressPct: Math.round((data.stress_score || 0) * 100),
    emotion: data.emotion,
    emotionPct: Math.round((data.emotion_confidence ?? data.emotion_score ?? 0) * 100),
  };
  sessionHistory.push(item);
  if (sessionHistory.length > MAX_HISTORY) {
    sessionHistory.shift();
  }
  renderHistory();
}

function drawWaveform() {
  waveCtx.clearRect(0, 0, waveform.width, waveform.height);
  waveCtx.fillStyle = "#0b1325";
  waveCtx.fillRect(0, 0, waveform.width, waveform.height);
  waveCtx.lineWidth = 2;
  waveCtx.strokeStyle = "#6cd0ff";
  waveCtx.beginPath();
  const mid = waveform.height / 2;
  const buffer = latestBuffer;
  const step = Math.max(1, Math.floor(buffer.length / waveform.width));
  for (let i = 0; i < waveform.width; i++) {
    const idx = i * step;
    const val = buffer[idx] || 0;
    const y = mid + val * mid;
    if (i === 0) waveCtx.moveTo(i, y);
    else waveCtx.lineTo(i, y);
  }
  waveCtx.stroke();
}

function drawSpectrogram() {
  if (!analyser) return;
  const fft = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(fft);
  const { width, height } = spectrogram;
  const imageData = specCtx.getImageData(1, 0, width - 1, height);
  specCtx.putImageData(imageData, 0, 0);
  for (let y = 0; y < height; y++) {
    const index = Math.floor((y / height) * fft.length);
    const value = fft[index];
    specCtx.fillStyle = `rgb(${value}, ${value * 0.6}, ${255 - value})`;
    specCtx.fillRect(width - 1, height - y, 1, 1);
  }
}

function loopDraw() {
  drawWaveform();
  drawSpectrogram();
  drawId = requestAnimationFrame(loopDraw);
}

function downsampleBuffer(buffer, sampleRate, outRate) {
  if (outRate === sampleRate) return buffer;
  const ratio = sampleRate / outRate;
  const outLen = Math.round(buffer.length / ratio);
  const result = new Float32Array(outLen);
  let offset = 0;
  for (let i = 0; i < outLen; i++) {
    const nextOffset = Math.round((i + 1) * ratio);
    let sum = 0;
    let count = 0;
    for (let j = offset; j < nextOffset && j < buffer.length; j++) {
      sum += buffer[j];
      count++;
    }
    result[i] = count ? sum / count : 0;
    offset = nextOffset;
  }
  return result;
}

function floatTo16BitPCM(float32) {
  const buffer = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    buffer[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return buffer;
}

function encodeWavFromInt16(chunks, sampleRate) {
  const totalLength = chunks.reduce((sum, c) => sum + c.length, 0);
  const buffer = new ArrayBuffer(44 + totalLength * 2);
  const view = new DataView(buffer);

  function writeString(offset, s) {
    for (let i = 0; i < s.length; i++) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + totalLength * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, totalLength * 2, true);

  let offset = 44;
  chunks.forEach((chunk) => {
    for (let i = 0; i < chunk.length; i++) {
      view.setInt16(offset, chunk[i], true);
      offset += 2;
    }
  });
  return new Blob([buffer], { type: "audio/wav" });
}

function flattenChunks(chunks) {
  const totalLength = chunks.reduce((sum, c) => sum + c.length, 0);
  const merged = new Int16Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

function tailSamples(int16Data, sampleRate, maxSeconds) {
  const maxSamples = Math.max(1, Math.floor(sampleRate * maxSeconds));
  if (int16Data.length <= maxSamples) return int16Data;
  return int16Data.slice(int16Data.length - maxSamples);
}

async function analyzeRecordedAudio() {
  if (!recordedChunks.length) return;
  const merged = flattenChunks(recordedChunks);
  const totalSeconds = merged.length / TARGET_SAMPLE_RATE;

  async function requestAnalyze(seconds, timeoutMs, statusLabel, endpoint) {
    const clipped = tailSamples(merged, TARGET_SAMPLE_RATE, seconds);
    const wavBlob = encodeWavFromInt16([clipped], TARGET_SAMPLE_RATE);
    if (wavBlob.size <= 44) return null;

    setStatus(statusLabel);
    const formData = new FormData();
    formData.append("file", wavBlob, "recording.wav");
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(endpoint, { method: "POST", body: formData, signal: controller.signal });
      return await res.json();
    } finally {
      clearTimeout(timeoutId);
    }
  }

  function applyData(data) {
    if (!data || data.error) return false;
    updateAnalysisUI(data);
    return true;
  }

  const quickSeconds = Math.max(1.5, Math.min(totalSeconds, QUICK_STOP_ANALYZE_SECONDS));
  let quickData;
  try {
    quickData = await requestAnalyze(quickSeconds, ANALYZE_TIMEOUT_MS, "Processing quick response...", "/analyze-fast");
  } catch (err) {
    if (!(err && err.name === "AbortError")) {
      throw err;
    }
    quickData = await requestAnalyze(1.5, ANALYZE_TIMEOUT_MS, "Retrying quick response...", "/analyze-fast");
  }
  const hasQuick = applyData(quickData);
  if (hasQuick) setStatus("Quick result ready");

  const needsRefine = totalSeconds > QUICK_STOP_ANALYZE_SECONDS + 0.1;
  if (!needsRefine) {
    if (!hasQuick && quickData && quickData.error) {
      setStatus(`Analyze failed: ${quickData.error}`);
    } else if (hasQuick) {
      setStatus("Recording analyzed");
    }
    return;
  }

  let fullData;
  try {
    const fullSeconds = Math.min(totalSeconds, MAX_STOP_ANALYZE_SECONDS);
    fullData = await requestAnalyze(fullSeconds, ANALYZE_TIMEOUT_MS, "Refining with up to 20s audio...", "/analyze");
  } catch (err) {
    if (!hasQuick) throw err;
    setStatus("Quick result shown (20s refinement timed out)");
    return;
  }

  const hasFull = applyData(fullData);
  if (hasFull) {
    setStatus("Recording analyzed (20s)");
  } else if (!hasQuick && fullData && fullData.error) {
    setStatus(`Analyze failed: ${fullData.error}`);
  } else if (hasQuick) {
    setStatus("Recording analyzed");
  }
}

function updateAnalysisUI(data) {
  const stressPct = Math.round((data.stress_score || 0) * 100);
  const stressConfPct = Math.round((data.stress_confidence ?? data.stress_score ?? 0) * 100);
  const emotionConfPct = Math.round((data.emotion_confidence ?? data.emotion_score ?? 0) * 100);

  stressLevel.textContent = `${data.stress_level} (${stressPct}%)`;
  stressBar.style.width = `${stressPct}%`;
  stressConfidence.textContent = `${stressConfPct}%`;
  emotionValue.textContent = data.emotion;
  emotionConfidence.textContent = `${emotionConfPct}%`;

  pushHistory(data);
}

async function startLive() {
  startBtn.disabled = true;
  stopBtn.disabled = false;
  setStatus("Starting...");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Microphone API unavailable");
    startBtn.disabled = false;
    stopBtn.disabled = true;
    return;
  }
  if (typeof io === "undefined") {
    setStatus("Socket.IO not loaded");
    startBtn.disabled = false;
    stopBtn.disabled = true;
    return;
  }

  stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  recordedChunks = [];
  liveAnalysisCount = 0;
  audioCtx = new AudioContext();
  source = audioCtx.createMediaStreamSource(stream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;

  processor = audioCtx.createScriptProcessor(2048, 1, 1);
  source.connect(analyser);
  source.connect(processor);
  processor.connect(audioCtx.destination);

  socket = io();
  socket.on("connect", () => {
    socket.emit("config", { sample_rate: TARGET_SAMPLE_RATE });
    setStatus("Live (socket connected)");
  });
  socket.on("analysis", (data) => {
    liveAnalysisCount += 1;
    updateAnalysisUI(data);
    setStatus("Live (receiving)");
  });
  socket.on("connect_error", () => {
    setStatus("Socket error");
  });
  socket.on("disconnect", () => {
    setStatus("Socket disconnected");
  });

  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    latestBuffer = input.slice(0);
    const downsampled = downsampleBuffer(input, audioCtx.sampleRate, TARGET_SAMPLE_RATE);
    const pcm16 = floatTo16BitPCM(downsampled);
    recordedChunks.push(pcm16);
    if (socket && socket.connected) {
      socket.emit("audio_chunk", pcm16.buffer);
    }
  };

  startTimer();
  loopDraw();
}

async function stopLive() {
  if (processor) processor.disconnect();
  if (source) source.disconnect();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (audioCtx) audioCtx.close();
  if (socket) socket.disconnect();
  if (drawId) cancelAnimationFrame(drawId);
  stopTimer();
  if (recordedChunks.length) {
    try {
      await analyzeRecordedAudio();
    } catch (err) {
      console.error(err);
      if (err && err.name === "AbortError") {
        setStatus("Processing timed out. Try a shorter recording.");
      } else {
        setStatus("Recording analyze failed");
      }
    }
  } else {
    setStatus("Idle");
  }
  startBtn.disabled = false;
  stopBtn.disabled = true;
}

startBtn.addEventListener("click", () => {
  startLive().catch((err) => {
    console.error(err);
    setStatus("Mic error/permission denied");
    stopTimer();
    startBtn.disabled = false;
    stopBtn.disabled = true;
  });
});
if (themeToggle) {
  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    setTheme(current === "dark" ? "light" : "dark");
  });
}
stopBtn.addEventListener("click", () => {
  stopLive().catch((err) => {
    console.error(err);
    setStatus("Stop failed");
    startBtn.disabled = false;
    stopBtn.disabled = true;
  });
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;
  uploadStatus.textContent = "Analyzing...";
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch("/analyze", { method: "POST", body: formData });
  const data = await res.json();
  if (data.error) {
    uploadStatus.textContent = data.error;
    return;
  }
  uploadStatus.textContent = "Done";
  updateAnalysisUI(data);
});

initTheme();
setStatus("Idle");
renderHistory();

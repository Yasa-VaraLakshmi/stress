from __future__ import annotations

import io
import json
import math
import os
from array import array
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import librosa
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO


APP_SAMPLE_RATE = 16000
MODEL_PATH = "model.joblib"
_MODEL_CACHE: dict[str, Any] | None = None
MODEL_WINDOW_SECONDS = 2.5
MAX_ANALYSIS_SECONDS = 20.0
FAST_ANALYSIS_SECONDS = MODEL_WINDOW_SECONDS
FULL_ANALYSIS_HOP_SECONDS = 1.25
MAX_FULL_WINDOWS = 16
MAX_FFT = 1024

app = Flask(__name__, static_folder="static", static_url_path="/static")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
client_config: dict[str, int] = {}
audio_buffers: dict[str, array] = {}
analysis_counts: dict[str, int] = {}


@dataclass
class Features:
    amplitude_mean: float
    amplitude_std: float
    rms_mean: float
    rms_std: float
    db: float
    pitch_hz: float
    jitter: float
    shimmer: float
    zcr_mean: float
    zcr_std: float
    mfcc: list[float]
    mfcc_delta: list[float]
    mfcc_delta2: list[float]
    chroma: list[float]
    centroid_hz: float
    formants_hz: list[float]
    prosody_pitch_mean: float
    prosody_pitch_range: float
    speech_rate: float


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def preprocess_audio(y: np.ndarray, trim_silence: bool = True) -> np.ndarray:
    if y.size == 0:
        return y
    y = librosa.util.normalize(y)
    if trim_silence:
        y_trim, _ = librosa.effects.trim(y, top_db=30)
        if y_trim.size > 0:
            y = y_trim
    return y.astype(np.float32)


def estimate_pitch(y: np.ndarray, sr: int) -> tuple[float, list[float]]:
    if y.size < 32:
        return 0.0, []
    f0 = librosa.yin(y, fmin=80, fmax=300, sr=sr, frame_length=1024, hop_length=256)
    f0 = f0[np.isfinite(f0)]
    f0 = f0[(f0 > 0) & (f0 < 500)]
    if f0.size == 0:
        return 0.0, []
    return float(np.mean(f0)), f0.tolist()


def spectral_centroid(y: np.ndarray, sr: int) -> float:
    n_fft = min(MAX_FFT, max(256, int(2 ** math.floor(math.log2(len(y)))))) if len(y) > 0 else 256
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft)
    return float(np.mean(centroid))


def frame_audio(y: np.ndarray, sr: int, frame_ms: float, hop_ms: float) -> tuple[np.ndarray, int, int]:
    frame_len = int(sr * frame_ms / 1000.0)
    hop_len = int(sr * hop_ms / 1000.0)
    if frame_len <= 0 or hop_len <= 0 or y.size < frame_len:
        return np.empty((0, 0)), frame_len, hop_len
    frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len).T
    return frames, frame_len, hop_len


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame**2)))


def estimate_speech_rate(y: np.ndarray, sr: int) -> float:
    n_fft = min(MAX_FFT, max(256, int(2 ** math.floor(math.log2(len(y)))))) if len(y) > 0 else 256
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, n_fft=n_fft, hop_length=256)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, backtrack=False)
    duration = len(y) / sr
    if duration <= 0:
        return 0.0
    return float(len(onsets) / duration)


def estimate_formants(y: np.ndarray, sr: int) -> list[float]:
    if y.size < sr // 10:
        return []
    try:
        lpc = librosa.lpc(y, order=12)
    except Exception:
        return []
    roots = np.roots(lpc)
    roots = roots[np.imag(roots) >= 0]
    ang = np.arctan2(np.imag(roots), np.real(roots))
    freqs = ang * (sr / (2 * math.pi))
    formants = sorted([f for f in freqs if 90 < f < 3500])
    return [float(f) for f in formants[:3]]


def estimate_zcr(y: np.ndarray) -> tuple[float, float]:
    if y.size == 0:
        return 0.0, 0.0
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=1024, hop_length=256)
    return float(np.mean(zcr)), float(np.std(zcr))


def compute_features(y: np.ndarray, sr: int, fast: bool = False) -> Features:
    if y.size == 0:
        return Features(0, 0, 0, 0, -120, 0, 0, 0, 0, 0, [], [], [], [], 0, [], 0, 0, 0)

    y = preprocess_audio(y, trim_silence=not fast)
    if y.size < int(0.08 * sr):
        return Features(0, 0, 0, 0, -120, 0, 0, 0, 0, 0, [], [], [], [], 0, [], 0, 0, 0)
    frames, _, _ = frame_audio(y, sr, frame_ms=30, hop_ms=15)
    envelope = np.array([rms(f) for f in frames]) if frames.size else np.array([rms(y)])
    amplitude_mean = float(np.mean(np.abs(y)))
    amplitude_std = float(np.std(np.abs(y)))
    rms_mean = float(np.mean(envelope))
    rms_std = float(np.std(envelope))
    db = float(20 * np.log10(rms_mean + 1e-12))

    pitch_hz = 0.0
    pitch_vals: list[float] = []
    prosody_pitch_mean = 0.0
    prosody_pitch_range = 0.0
    if not fast:
        pitch_hz, pitch_vals = estimate_pitch(y, sr)
        prosody_pitch_mean = pitch_hz
        prosody_pitch_range = float(max(pitch_vals) - min(pitch_vals)) if len(pitch_vals) > 1 else 0.0

    jitter = 0.0
    if (not fast) and len(pitch_vals) > 2:
        periods = [1.0 / p for p in pitch_vals if p > 0]
        diffs = np.abs(np.diff(periods))
        if np.mean(periods) > 0:
            jitter = float(np.mean(diffs) / np.mean(periods))

    shimmer = 0.0
    if envelope.size > 1 and rms_mean > 0:
        shimmer = float(np.mean(np.abs(np.diff(envelope))) / rms_mean)

    zcr_mean, zcr_std = estimate_zcr(y)
    centroid_hz = spectral_centroid(y, sr)
    speech_rate = 0.0 if fast else estimate_speech_rate(y, sr)
    formants = [] if fast else estimate_formants(y, sr)

    n_fft = min(MAX_FFT, max(256, int(2 ** math.floor(math.log2(len(y)))))) if len(y) > 0 else 256
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=n_fft)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft)

    mfcc_mean = np.mean(mfcc, axis=1).tolist()
    mfcc_delta_mean = np.mean(mfcc_delta, axis=1).tolist()
    mfcc_delta2_mean = np.mean(mfcc_delta2, axis=1).tolist()
    chroma_mean = np.mean(chroma, axis=1).tolist()

    return Features(
        amplitude_mean=amplitude_mean,
        amplitude_std=amplitude_std,
        rms_mean=rms_mean,
        rms_std=rms_std,
        db=db,
        pitch_hz=pitch_hz,
        jitter=jitter,
        shimmer=shimmer,
        zcr_mean=zcr_mean,
        zcr_std=zcr_std,
        mfcc=mfcc_mean,
        mfcc_delta=mfcc_delta_mean,
        mfcc_delta2=mfcc_delta2_mean,
        chroma=chroma_mean,
        centroid_hz=centroid_hz,
        formants_hz=formants,
        prosody_pitch_mean=prosody_pitch_mean,
        prosody_pitch_range=prosody_pitch_range,
        speech_rate=speech_rate,
    )


def analyze_pcm(pcm: array, sample_rate: int, fast: bool = False, max_seconds: float | None = None) -> Features:
    if len(pcm) == 0:
        return Features(0, 0, 0, 0, -120, 0, 0, 0, 0, 0, [], [], [], [], 0, [], 0, 0, 0)
    y = np.array(pcm, dtype=np.float32) / 32768.0
    if sample_rate != APP_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=APP_SAMPLE_RATE)
        sample_rate = APP_SAMPLE_RATE
    max_secs = MAX_ANALYSIS_SECONDS if max_seconds is None else max(0.1, float(max_seconds))
    max_samples = int(APP_SAMPLE_RATE * max_secs)
    if y.size > max_samples:
        y = y[-max_samples:]
    return compute_features(y, sample_rate, fast=fast)


def analyze_wav_bytes(data: bytes, fast: bool = False, max_seconds: float | None = None) -> Features:
    y, sr = librosa.load(io.BytesIO(data), sr=APP_SAMPLE_RATE, mono=True)
    max_secs = MAX_ANALYSIS_SECONDS if max_seconds is None else max(0.1, float(max_seconds))
    max_samples = int(APP_SAMPLE_RATE * max_secs)
    if y.size > max_samples:
        y = y[-max_samples:]
    return compute_features(y, APP_SAMPLE_RATE, fast=fast)


def features_to_vector(features: Features) -> np.ndarray:
    base = [
        features.amplitude_mean,
        features.amplitude_std,
        features.rms_mean,
        features.rms_std,
        features.db,
        features.pitch_hz,
        features.jitter,
        features.shimmer,
        features.zcr_mean,
        features.zcr_std,
        features.centroid_hz,
        features.prosody_pitch_mean,
        features.prosody_pitch_range,
        features.speech_rate,
    ]
    mfcc = features.mfcc if features.mfcc else [0.0] * 13
    mfcc_delta = features.mfcc_delta if features.mfcc_delta else [0.0] * 13
    mfcc_delta2 = features.mfcc_delta2 if features.mfcc_delta2 else [0.0] * 13
    chroma = features.chroma if features.chroma else [0.0] * 12
    formants = list(features.formants_hz) if features.formants_hz else []
    if len(formants) < 3:
        formants += [0.0] * (3 - len(formants))
    formants = formants[:3]
    vec = np.array(base + mfcc + mfcc_delta + mfcc_delta2 + chroma + formants, dtype=np.float32)
    return vec


def predict(features: Features) -> dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is None and os.path.exists(MODEL_PATH):
        _MODEL_CACHE = joblib.load(MODEL_PATH)
    model = _MODEL_CACHE
    if model and model.get("type") == "ml":
        try:
            scaler = model["scaler"]
            clf_emotion = model["emotion_model"]
            clf_stress = model["stress_model"]
            vec = features_to_vector(features).reshape(1, -1)
            vec = scaler.transform(vec)
            emotion_probs = clf_emotion.predict_proba(vec)[0]
            stress_probs = clf_stress.predict_proba(vec)[0]
            emotion = clf_emotion.classes_[int(np.argmax(emotion_probs))]
            stress_level = clf_stress.classes_[int(np.argmax(stress_probs))]
            stress_score = float(np.max(stress_probs))
            emotion_score = float(np.max(emotion_probs))
            if features.rms_mean < 0.01 or features.db < -35:
                return {
                    "stress_level": "low",
                    "stress_score": 0.1,
                    "stress_confidence": 0.1,
                    "emotion": "neutral",
                    "emotion_score": 0.2,
                    "emotion_confidence": 0.2,
                    "model": "ml",
                }
            if emotion_score < 0.4:
                emotion = "neutral"
            return {
                "stress_level": stress_level,
                "stress_score": stress_score,
                "stress_confidence": stress_score,
                "emotion": emotion,
                "emotion_score": emotion_score,
                "emotion_confidence": emotion_score,
                "model": "ml",
            }
        except Exception:
            # Handles stale/shape-mismatched model artifacts until retraining completes.
            pass
    score = clamp01(
        0.35 * clamp01((features.db + 60) / 40)
        + 0.3 * clamp01((features.pitch_hz - 80) / 220)
        + 0.2 * clamp01(features.jitter * 10)
        + 0.15 * clamp01(features.shimmer * 5)
    )
    if score < 0.35:
        stress_level = "low"
    elif score < 0.65:
        stress_level = "medium"
    else:
        stress_level = "high"

    if score > 0.75 and features.pitch_hz > 190 and features.db > -18:
        emotion = "angry"
    elif score > 0.7 and features.pitch_hz < 140:
        emotion = "fearful"
    elif score < 0.25 and features.pitch_hz < 135:
        emotion = "neutral"
    elif score < 0.45 and features.pitch_hz > 180:
        emotion = "happy"
    elif 0.35 <= score <= 0.6 and features.db < -28:
        emotion = "sad"
    elif score > 0.6 and features.centroid_hz > 2200 and features.db < -15:
        emotion = "disgust"
    elif score > 0.65 and features.pitch_hz > 220 and features.prosody_pitch_range > 80:
        emotion = "surprised"
    else:
        emotion = "neutral"

    confidence = clamp01(0.5 + (score - 0.5) * 0.2)
    return {
        "stress_level": stress_level,
        "stress_score": score,
        "stress_confidence": confidence,
        "emotion": emotion,
        "emotion_score": confidence,
        "emotion_confidence": confidence,
        "model": "rule",
    }


def split_windows(y: np.ndarray, window_samples: int, hop_samples: int, max_windows: int) -> list[np.ndarray]:
    if y.size == 0:
        return []
    if y.size <= window_samples:
        return [y]
    windows: list[np.ndarray] = []
    for start in range(0, y.size - window_samples + 1, hop_samples):
        windows.append(y[start : start + window_samples])
    if not windows:
        windows = [y[-window_samples:]]
    if len(windows) > max_windows:
        windows = windows[-max_windows:]
    return windows


def analyze_wav_window_features(
    data: bytes, window_seconds: float, hop_seconds: float, max_total_seconds: float, fast: bool = False
) -> list[Features]:
    y, _ = librosa.load(io.BytesIO(data), sr=APP_SAMPLE_RATE, mono=True)
    max_samples = int(APP_SAMPLE_RATE * max(0.1, float(max_total_seconds)))
    if y.size > max_samples:
        y = y[-max_samples:]
    window_samples = max(1, int(APP_SAMPLE_RATE * max(0.1, float(window_seconds))))
    hop_samples = max(1, int(APP_SAMPLE_RATE * max(0.05, float(hop_seconds))))
    chunks = split_windows(y, window_samples=window_samples, hop_samples=hop_samples, max_windows=MAX_FULL_WINDOWS)
    return [compute_features(chunk, APP_SAMPLE_RATE, fast=fast) for chunk in chunks]


def aggregate_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    if not predictions:
        return {
            "stress_level": "low",
            "stress_score": 0.0,
            "stress_confidence": 0.0,
            "emotion": "neutral",
            "emotion_score": 0.0,
            "emotion_confidence": 0.0,
            "model": "rule",
        }

    stress_levels: dict[str, int] = {}
    emotion_levels: dict[str, int] = {}
    for pred in predictions:
        stress_levels[pred["stress_level"]] = stress_levels.get(pred["stress_level"], 0) + 1
        emotion_levels[pred["emotion"]] = emotion_levels.get(pred["emotion"], 0) + 1

    stress_level = max(
        stress_levels.items(),
        key=lambda kv: (kv[1], np.mean([p["stress_score"] for p in predictions if p["stress_level"] == kv[0]])),
    )[0]
    emotion = max(
        emotion_levels.items(),
        key=lambda kv: (
            kv[1],
            np.mean([p.get("emotion_confidence", p.get("emotion_score", 0.0)) for p in predictions if p["emotion"] == kv[0]]),
        ),
    )[0]

    stress_scores = [float(p.get("stress_score", 0.0)) for p in predictions]
    stress_conf = [float(p.get("stress_confidence", p.get("stress_score", 0.0))) for p in predictions]
    emotion_conf = [float(p.get("emotion_confidence", p.get("emotion_score", 0.0))) for p in predictions]
    return {
        "stress_level": stress_level,
        "stress_score": float(np.mean(stress_scores)),
        "stress_confidence": float(np.mean(stress_conf)),
        "emotion": emotion,
        "emotion_score": float(np.mean(emotion_conf)),
        "emotion_confidence": float(np.mean(emotion_conf)),
        "model": predictions[-1].get("model", "ml"),
    }


def prewarm_model() -> None:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None or not os.path.exists(MODEL_PATH):
        return
    try:
        _MODEL_CACHE = joblib.load(MODEL_PATH)
        print(f"Model preloaded from {MODEL_PATH}")
    except Exception:
        # Keep lazy fallback path in predict().
        _MODEL_CACHE = None


@app.get("/")
def index() -> Any:
    return send_from_directory("static", "index.html")


@app.post("/analyze")
def analyze() -> Any:
    if "file" not in request.files:
        return jsonify({"error": "Missing file"}), 400
    file = request.files["file"]
    if not file.filename.lower().endswith(".wav"):
        return jsonify({"error": "Only .wav files are supported"}), 400
    data = file.read()
    fast = request.args.get("fast", "0") == "1"
    try:
        if fast:
            features = analyze_wav_bytes(data, fast=True, max_seconds=FAST_ANALYSIS_SECONDS)
            prediction = predict(features)
        else:
            all_features = analyze_wav_window_features(
                data,
                window_seconds=MODEL_WINDOW_SECONDS,
                hop_seconds=FULL_ANALYSIS_HOP_SECONDS,
                max_total_seconds=MAX_ANALYSIS_SECONDS,
                fast=False,
            )
            features = all_features[-1]
            prediction = aggregate_predictions([predict(f) for f in all_features])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    payload = asdict(features)
    payload.update(prediction)
    return jsonify(json_safe(payload))


@app.post("/analyze-fast")
def analyze_fast() -> Any:
    if "file" not in request.files:
        return jsonify({"error": "Missing file"}), 400
    file = request.files["file"]
    if not file.filename.lower().endswith(".wav"):
        return jsonify({"error": "Only .wav files are supported"}), 400
    data = file.read()
    try:
        features = analyze_wav_bytes(data, fast=False, max_seconds=FAST_ANALYSIS_SECONDS)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    prediction = predict(features)
    payload = asdict(features)
    payload.update(prediction)
    return jsonify(json_safe(payload))


@socketio.on("config")
def configure(msg: dict[str, Any]) -> None:
    sample_rate = int(msg.get("sample_rate", APP_SAMPLE_RATE))
    client_config[request.sid] = sample_rate


@socketio.on("audio_chunk")
def audio_chunk(data: bytes) -> None:
    sample_rate = client_config.get(request.sid, APP_SAMPLE_RATE)
    pcm = array("h")
    pcm.frombytes(data)
    buf = audio_buffers.setdefault(request.sid, array("h"))
    buf.extend(pcm)
    window = int(sample_rate * 0.4)
    overlap = int(sample_rate * 0.2)
    if len(buf) < window:
        return
    segment = buf[-window:]
    if len(buf) > window + overlap:
        audio_buffers[request.sid] = array("h", buf[-overlap:])
    features = analyze_pcm(segment, sample_rate, fast=True, max_seconds=FAST_ANALYSIS_SECONDS)
    prediction = predict(features)
    payload = asdict(features)
    payload.update(prediction)
    socketio.emit("analysis", json_safe(payload), to=request.sid)
    analysis_counts[request.sid] = analysis_counts.get(request.sid, 0) + 1
    if analysis_counts[request.sid] == 1:
        print(f"Analysis streaming started for {request.sid}")


@socketio.on("disconnect")
def disconnect() -> None:
    client_config.pop(request.sid, None)
    audio_buffers.pop(request.sid, None)
    analysis_counts.pop(request.sid, None)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


if __name__ == "__main__":
    prewarm_model()
    socketio.run(app, host="0.0.0.0", port=8000)

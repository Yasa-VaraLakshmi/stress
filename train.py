from __future__ import annotations

import argparse
import glob
import os
import random
from typing import Any

import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from app import APP_SAMPLE_RATE, Features, compute_features, features_to_vector


DATA_DIR = "datasets"
MODEL_PATH = "model.joblib"

EMOTION_MAP_RAVDESS = {
    "01": "neutral",
    "02": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTION_MAP_CREMA = {
    "NEU": "neutral",
    "HAP": "happy",
    "SAD": "sad",
    "ANG": "angry",
    "FEA": "fearful",
    "DIS": "disgust",
}

EMOTION_MAP_TESS = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
    "disgust": "disgust",
    "ps": "surprised",
}

EMOTION_MAP_SAVEE = {
    "n": "neutral",
    "h": "happy",
    "sa": "sad",
    "a": "angry",
    "f": "fearful",
    "d": "disgust",
    "su": "surprised",
}

STRESS_MAP = {
    "neutral": "low",
    "happy": "low",
    "sad": "medium",
    "angry": "high",
    "fearful": "high",
    "disgust": "high",
    "surprised": "high",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def collect_ravdess(root: str) -> list[tuple[str, str]]:
    files = glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)
    items = []
    for path in files:
        name = os.path.basename(path)
        parts = name.split("-")
        if len(parts) < 3:
            continue
        emo_code = parts[2]
        emotion = EMOTION_MAP_RAVDESS.get(emo_code)
        if emotion:
            items.append((path, emotion))
    return items


def collect_crema(root: str) -> list[tuple[str, str]]:
    files = glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)
    items = []
    for path in files:
        name = os.path.basename(path)
        parts = name.split("_")
        if len(parts) < 3:
            continue
        emo_code = parts[2]
        emotion = EMOTION_MAP_CREMA.get(emo_code)
        if emotion:
            items.append((path, emotion))
    return items


def collect_tess(root: str) -> list[tuple[str, str]]:
    files = glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)
    items = []
    for path in files:
        folder = os.path.basename(os.path.dirname(path)).lower()
        for key, emotion in EMOTION_MAP_TESS.items():
            if key in folder:
                items.append((path, emotion))
                break
    return items


def collect_savee(root: str) -> list[tuple[str, str]]:
    files = glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)
    items = []
    for path in files:
        name = os.path.basename(path).lower()
        code = None
        if "_" in name:
            code = name.split("_")[1][:2]
        if not code:
            continue
        code = code.strip("0123456789")
        emotion = EMOTION_MAP_SAVEE.get(code)
        if emotion:
            items.append((path, emotion))
    return items


def collect_all(data_dir: str) -> list[tuple[str, str]]:
    items = []
    for root, collector in [
        ("RAVDESS", collect_ravdess),
        ("CREMA-D", collect_crema),
        ("TESS", collect_tess),
        ("SAVEE", collect_savee),
    ]:
        path = os.path.join(data_dir, root)
        if os.path.isdir(path):
            ds_items = collector(path)
            print(f"{root}: {len(ds_items)} files")
            items.extend(ds_items)
    return items


def load_audio(path: str, max_seconds: float) -> np.ndarray:
    y, sr = librosa.load(path, sr=APP_SAMPLE_RATE, mono=True, duration=max_seconds)
    return y


def build_features(items: list[tuple[str, str]], max_seconds: float) -> tuple[np.ndarray, list[str]]:
    X = []
    y = []
    for idx, (path, emotion) in enumerate(items, start=1):
        audio = load_audio(path, max_seconds=max_seconds)
        feats: Features = compute_features(audio, APP_SAMPLE_RATE)
        vec = features_to_vector(feats)
        X.append(vec)
        y.append(emotion)
        if idx % 500 == 0:
            print(f"Processed {idx}/{len(items)} files...")
    return np.vstack(X), y


def evaluate_task(y_true: list[str], y_pred: list[str], label: str) -> dict[str, Any]:
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    labels = sorted(set(y_true))
    conf = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n{label} Metrics")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"\n{label} Report")
    print(classification_report(y_true, y_pred, zero_division=0))
    print(f"{label} Confusion Matrix (labels={labels})")
    print(conf)

    return {
        "accuracy": float(accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "labels": labels,
        "confusion_matrix": conf.tolist(),
    }


def train_models(X: np.ndarray, y: list[str]) -> dict[str, Any]:
    stress_labels = [STRESS_MAP.get(label, "low") for label in y]
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, stress_labels, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    emotion_model = RandomForestClassifier(
        n_estimators=400,
        max_depth=28,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    stress_model = RandomForestClassifier(
        n_estimators=400,
        max_depth=28,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )

    emotion_model.fit(X_train, y_train)
    stress_model.fit(X_train, s_train)

    y_pred = emotion_model.predict(X_test)
    s_pred = stress_model.predict(X_test)

    emotion_metrics = evaluate_task(y_test, y_pred, "Emotion")
    stress_metrics = evaluate_task(s_test, s_pred, "Stress")

    return {
        "type": "ml",
        "sample_rate": APP_SAMPLE_RATE,
        "scaler": scaler,
        "emotion_model": emotion_model,
        "stress_model": stress_model,
        "emotion_labels": sorted(set(y)),
        "stress_labels": sorted(set(stress_labels)),
        "metrics": {
            "emotion": emotion_metrics,
            "stress": stress_metrics,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=2.5)
    args = parser.parse_args()

    seed_everything(args.seed)
    items = collect_all(args.data)
    if not items:
        print("No dataset files found. See README for dataset layout.")
        return

    print(f"Total samples: {len(items)}")
    X, y = build_features(items, max_seconds=args.max_seconds)
    print(f"Feature matrix shape: {X.shape}")

    model = train_models(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()

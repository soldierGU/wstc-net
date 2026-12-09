"""Frozen split I/O and recording-level metrics for WSTC-Net."""
import wave
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .data import decode_pcm, preprocess
from .model import RawDirect
from .runtime import ROOT, catalog, read_json, sha256, source_threshold

import torch


def entry_for(run):
    config = catalog()
    entries = {entry["run"]: entry for entry in config["runs"]}
    if run not in entries:
        raise ValueError(f"Unknown run {run}. See config/runs.json.")
    entry = entries[run]
    return entry, config["settings"][entry["setting"]]


def reference_file(entry, filename, hash_key):
    file = ROOT / entry["reference"] / filename
    if sha256(file) != entry[hash_key]:
        raise ValueError(f"Reference artifact hash mismatch: {file}")
    return file


def saved_scores(entry, role):
    prefix = "validation" if role == "validation" else "evaluation"
    filename = "validation_predictions.npz" if role == "validation" else "predictions.npz"
    path = reference_file(entry, filename, f"{prefix}_sha256")
    with np.load(path, allow_pickle=False) as values:
        return values["index"], values["label"], values["score"]


def dataset_records(dataset):
    spec = read_json(ROOT / f"config/{dataset}_recordings.json")
    return spec["records"], spec["sample_rate"]


def recordings(setting, role, data_root, indices=None):
    records, rate = dataset_records(setting["dataset"])
    ids = np.asarray(setting["splits"][role] if indices is None else indices, dtype=np.int32)
    clips = np.empty((len(ids), 8, 2048), dtype=np.float32)
    labels = np.empty(len(ids), dtype=np.int64)
    root = Path(data_root).resolve()
    for row, index in enumerate(ids):
        record = records[str(index)]
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"WAV path escapes data root: {path}")
        with wave.open(str(path), "rb") as audio:
            channels, width, actual_rate, frames, compression, _ = audio.getparams()
            if channels != 1 or actual_rate != rate or frames != record["frames"] or compression != "NONE":
                raise ValueError(f"WAV header differs from the frozen manifest: {path}")
            for column, start in enumerate(record["starts"]):
                audio.setpos(start)
                clips[row, column] = decode_pcm(audio.readframes(2048), width)
        labels[row] = record["label"]
    return ids, labels, preprocess(clips, setting["scale"])


def metrics(labels, scores, threshold=0.5):
    predictions = scores > threshold
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "pauc10": float(roc_auc_score(labels, scores, max_fpr=0.1)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "fpr": float(predictions[labels == 0].mean()),
        "recall": float(predictions[labels == 1].mean()),
    }


def threshold_for(labels, scores):
    return source_threshold(scores[labels == 0], 0.05)


def make_model(entry, device, fp32=False, checkpoint=None, pretrained=False):
    device = torch.device(device)
    if device.type not in {"cpu","cuda"}:
        raise ValueError("Use a CPU or CUDA device")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if not fp32 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is unavailable. Use --fp32 or CPU.")
    model = RawDirect(seed=entry["seed"], pretrained=pretrained, amp=not fp32)
    if checkpoint is None and not pretrained:
        checkpoint = ROOT / entry["checkpoint"]
        if sha256(checkpoint) != entry["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint hash mismatch: {checkpoint}. Run git lfs pull.")
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device)

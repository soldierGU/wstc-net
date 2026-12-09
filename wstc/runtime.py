import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_digest(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def catalog():
    return read_json(ROOT / "config" / "runs.json")


@torch.no_grad()
def predict_recordings(model, x, device=None, batch=64):
    """x is already preprocessed [N, 8, 2048]; mean probabilities, not logits."""
    if batch <= 0:
        raise ValueError("Batch must be positive")
    if x.ndim != 3 or x.shape[1:] != (8, 2048) or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite [N, 8, 2048] input")
    device = device or next(model.parameters()).device
    model.eval()
    flat = np.asarray(x, dtype=np.float32).reshape(-1, 1, 2048)
    q = []
    for j in range(0, len(flat), batch):
        logits = model(torch.from_numpy(flat[j:j + batch]).to(device))
        q.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(q).reshape(len(x), 8).mean(1)


def source_threshold(scores, alpha):
    k = int(np.floor(alpha * len(scores)))
    return float(np.sort(scores)[len(scores) - k - 1])


def exposure(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.permutation((np.arange(n)[:, None] * 8 +
                         np.array([2 * (ep % 4), 2 * (ep % 4) + 1])[None, :]).reshape(-1))
        for ep in range(8)
    ])

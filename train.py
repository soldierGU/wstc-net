"""Train one WSTC-Net run and select the earliest minimum validation BCE checkpoint."""
import argparse
import json
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from wstc.reproduce import entry_for, make_model, recordings, reference_file, threshold_for
from wstc.runtime import exposure, predict_recordings, save_json, state_digest


def optimizer(model, recipe):
    if recipe == "idmt-group-lr":
        backbone = [p for name, p in model.named_parameters() if name.startswith("core.")]
        correction = [p for name, p in model.named_parameters() if not name.startswith("core.")]
        return torch.optim.AdamW(
            [{"params": backbone, "lr": 0.0003}, {"params": correction, "lr": 0.001}],
            weight_decay=0.0001,
        )
    lr = {"original": 0.001, "small-lr": 0.0003}[recipe]
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)


def train_epoch(model, opt, inputs, labels, order, device):
    model.train()
    total = 0.0
    for start in range(0, len(order), 32):
        indexes = torch.from_numpy(order[start : start + 32].astype(np.int64))
        opt.zero_grad(set_to_none=True)
        _, loss = model(inputs[indexes].to(device), labels[indexes].to(device))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += loss.item() * len(indexes)
    return total / len(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="a new directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    entry, setting = entry_for(args.run)
    seed = entry["seed"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = setting.get("cudnn_tf32", True)
    torch.backends.cuda.matmul.allow_tf32 = False
    schedule = np.load(reference_file(entry, "schedule.npy", "schedule_sha256"), allow_pickle=False)
    _, y_train, x_train = recordings(setting, "train", args.data_root)
    val_ids, y_val, x_val = recordings(setting, "validation", args.data_root)
    np.testing.assert_array_equal(schedule, exposure(len(y_train), seed))
    model = make_model(entry, args.device, args.fp32, pretrained=True)
    digest = state_digest(model.state_dict())
    if entry["initial_state_sha256"] and digest != entry["initial_state_sha256"]:
        raise RuntimeError("Model initialization does not match the historical state digest")
    opt = optimizer(model, setting["recipe"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    inputs = torch.from_numpy(x_train.reshape(-1, 1, 2048))
    labels = torch.from_numpy(np.repeat(y_train, 8))
    args.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    history = []
    for epoch, order in enumerate(schedule, start=1):
        loss = train_epoch(model, opt, inputs, labels, order, args.device)
        batch = 32 if setting["dataset"] == "dongguan" else 64
        val = predict_recordings(model, x_val, batch=batch)
        q = np.clip(val.astype(np.float64), np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        bce = float(np.mean(-y_val * np.log(q) - (1 - y_val) * np.log1p(-q)))
        if bce < best:
            best = bce
            temp = args.output / "best.tmp"
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, temp)
            temp.replace(args.output / "model.pt")
            save_json(args.output / "selection.json", {
                "run": args.run, "initial_state_sha256": digest,
                "best_epoch": epoch, "validation_bce": bce,
                "source_5pct_fpr_threshold": threshold_for(y_val, val),
            })
            np.savez_compressed(args.output / "validation_predictions.npz", index=val_ids, label=y_val, score=val)
        history.append({"epoch":epoch, "train_loss":loss, "validation_bce":bce})
        save_json(args.output / "history.json", history)
        print(json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()

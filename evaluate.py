"""Evaluate one frozen WSTC-Net run on WAV files or replay its archived probabilities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wstc.reproduce import (
    entry_for, make_model, metrics, recordings, saved_scores, threshold_for,
)
from wstc.runtime import predict_recordings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data-root", type=Path, help="directory containing extracted WAVs")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="evaluate a locally retrained model")
    parser.add_argument("--save-predictions", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fp32", action="store_true", help="disable CUDA BF16 autocast")
    args = parser.parse_args()
    if args.replay and args.checkpoint:
        parser.error("--checkpoint requires --data-root")
    torch.set_num_threads(4)
    entry, setting = entry_for(args.run)
    torch.backends.cudnn.allow_tf32 = setting.get("cudnn_tf32", True)
    if args.replay:
        ids, y, scores = saved_scores(entry, "evaluation")
        _, y_val, validation = saved_scores(entry, "validation")
    else:
        batch = 32 if setting["dataset"] == "dongguan" else 64
        model = make_model(entry, args.device, args.fp32, args.checkpoint)
        ids, y, x = recordings(setting, "evaluation", args.data_root)
        scores = predict_recordings(model, x, batch=batch)
        _, y_val, x_val = recordings(setting, "validation", args.data_root)
        validation = predict_recordings(model, x_val, batch=batch)
    result = {"run": args.run, "at_0_5": metrics(y, scores)}
    cutoff = threshold_for(y_val, validation)
    result["at_source_5pct_fpr"] = {"threshold": cutoff, **metrics(y, scores, cutoff)}
    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("wb") as file:
            np.savez_compressed(file, index=ids, label=y, score=scores)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

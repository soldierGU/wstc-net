"""Exercise training, serialization, frozen inference and manuscript replay."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from replay import replay
from train import optimizer, train_epoch
from wstc.reproduce import entry_for, make_model, recordings, reference_file, saved_scores
from wstc.runtime import catalog, exposure, predict_recordings, state_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idmt-root", type=Path)
    parser.add_argument("--dongguan-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-tolerance", type=float, default=0.035)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = catalog()
    seen = set()
    x = torch.randn(4, 1, 2048, generator=torch.Generator().manual_seed(4))
    y = torch.arange(4) % 2
    if len(config["runs"]) != 30:
        raise AssertionError("Expected 30 frozen WSTC-Net runs")
    for entry in config["runs"]:
        setting = config["settings"][entry["setting"]]
        path = reference_file(entry, "schedule.npy", "schedule_sha256")
        orders = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(orders, exposure(len(setting["splits"]["train"]), entry["seed"]))
        model = make_model(entry, args.device).eval()
        if entry["setting"] in seen:
            del model
            continue
        with torch.inference_mode():
            logits = model(x.to(args.device))
            if logits.shape != (4, 2) or not torch.isfinite(logits).all():
                raise AssertionError(f"Invalid logits from {entry['run']}")
        data_root = {"idmt": args.idmt_root, "dongguan": args.dongguan_root}[setting["dataset"]]
        if data_root is not None:
            ids, labels, scores = saved_scores(entry, "evaluation")
            sample = np.linspace(0, len(ids) - 1, 8, dtype=int)
            _, wave_labels, windows = recordings(setting, "evaluation", data_root, ids[sample])
            pred = predict_recordings(model, windows, batch=32 if setting["dataset"] == "dongguan" else 64)
            np.testing.assert_array_equal(wave_labels, labels[sample])
            np.testing.assert_allclose(pred, scores[sample], rtol=0, atol=args.sample_tolerance)
            print(f"{entry['setting']}: eight WAV predictions, max difference {abs(pred - scores[sample]).max():.6f}")
        else:
            print(f"{entry['setting']}: frozen forward pass")
        seen.add(entry["setting"])
        del model

    entry, setting = entry_for("idmt-unseen-work_to_hydr/20260930")
    model = make_model(entry, args.device, pretrained=True)
    before = state_digest(model.state_dict())
    if before != entry["initial_state_sha256"]:
        raise AssertionError("Pinned initialization differs from the archived training run")
    loss = train_epoch(model, optimizer(model, setting["recipe"]), x, y, np.arange(len(y)), args.device)
    after = state_digest(model.state_dict())
    if not np.isfinite(loss) or before == after:
        raise AssertionError("Training smoke test did not update the model")
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "smoke.pt"
        torch.save(model.state_dict(), path)
        loaded = make_model(entry, args.device, checkpoint=path).eval()
        if state_digest(loaded.state_dict()) != after:
            raise AssertionError("Saved weights changed during reload")
    aggregates = replay()
    expected = {"idmt-level": 93.09, "idmt-unseen": 93.13, "dongguan": 94.61,
                "idmt-level-low-knob": 79.12, "idmt-unseen-low-knob": 78.97}
    for scenario, auroc in expected.items():
        reported = aggregates[scenario]["auroc"]["mean_percent"]
        if round(reported, 2) != auroc:
            raise AssertionError(f"{scenario}: expected AUROC {auroc}, got {reported}")
    print(f"PASS: 30 checkpoints, {len(seen)} settings, one optimizer step (loss {loss:.5f}), five AUROC aggregates")


if __name__ == "__main__":
    main()

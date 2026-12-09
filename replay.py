"""Recompute the paper's WSTC-Net aggregates from the frozen score archives."""
import json
from collections import defaultdict

import numpy as np

from wstc.reproduce import dataset_records, metrics, saved_scores, threshold_for
from wstc.runtime import catalog


def replay():
    config = catalog()
    replicate = defaultdict(list)
    threshold_transfer = defaultdict(list)
    for entry in config["runs"]:
        direction = entry["setting"]
        setting = config["settings"][direction]
        scenario = setting["scenario"]
        ids, labels, scores = saved_scores(entry, "evaluation")
        _, val_labels, val_scores = saved_scores(entry, "validation")
        seed = entry["seed"]
        replicate[scenario, seed].append(metrics(labels, scores))

        if setting["dataset"] == "idmt":
            records, _ = dataset_records("idmt")
            low = np.array([label == 0 or float(records[str(i)]["knob"]) <= 6 for i, label in zip(ids, labels)])
            replicate[scenario + "-low-knob", seed].append(metrics(labels[low], scores[low]))
        if scenario == "idmt-unseen":
            m = metrics(labels, scores, threshold_for(val_labels, val_scores))
            threshold_transfer[direction].append({key: m[key] for key in ("fpr", "recall")})

    groups = defaultdict(list)
    for (scenario, seed), directional in sorted(replicate.items()):
        if len(directional) != 2:
            raise ValueError(f"{scenario}/{seed} is missing a direction")
        values = {key: np.mean([m[key] for m in directional]) for key in directional[0]}
        if scenario == "dongguan":
            values["weaker_direction_auroc"] = min(m["auroc"] for m in directional)
        groups[scenario].append(values)

    output = {}
    for scenario, runs in groups.items():
        if len(runs) != 5:
            raise ValueError(f"{scenario} does not contain five seeds")
        output[scenario] = {
            key: {"mean_percent": float(100 * np.mean([r[key] for r in runs])),
                  "sd_pp": float(100 * np.std([r[key] for r in runs], ddof=1))}
            for key in runs[0]
        }
    output["source_threshold_transfer"] = {
        key: {m: float(100 * np.mean([x[m] for x in rows])) for m in ("fpr", "recall")}
        for key, rows in threshold_transfer.items()
    }
    return output


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))

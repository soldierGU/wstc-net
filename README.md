# WSTC-Net

This repository contains the code and trained checkpoints for the paper *Acoustic Pipeline Leak Detection Under Background Interference via Spectral Token Correction*.

**Manuscript status:** Submitted to *Advanced Engineering Informatics* (AEI).

Waveform-Spectral Token Correction Network for acoustic pipeline leak detection. WSTC-Net adds learned temporal-spectral corrections to shape-aware waveform tokens before shared encoding. This research package contains the six frozen experiment settings and all 30 selected WSTC-Net checkpoints used for comparison.

## Setup

Use Python 3.11, Git LFS, and the appropriate PyTorch 2.6 CPU or CUDA build.

```bash
git lfs pull
python -m pip install -r requirements.txt
python setup_unishape.py --training
python smoke.py
```

The setup script retrieves the required files from the pinned UniShape author revision and checks their SHA-256 hashes. Add `--local-source /path/to/UniShape` to set up from a local copy. Evaluation of a frozen WSTC checkpoint only needs the upstream model code, installed by running `python setup_unishape.py` without arguments.

## Replay the manuscript results

```bash
python replay.py
python evaluate.py --run idmt-unseen-work_to_hydr/20260930 --replay
```

Replay recomputes the results from stored recording-level probabilities. The metrics average two directions within each seed, then summarize five seeds with a mean and sample standard deviation. Each recording probability is the mean of eight 2048-sample-window probabilities. Classification uses a strict cutoff of 0.5. IDMT threshold transfer selects a cutoff on source-validation normals for a nominal 5% FPR.

| Scenario | WSTC-Net mean AUROC | Setting names |
| --- | ---: | --- |
| IDMT background-level transfer | 93.09% | `idmt-level-work_low`, `idmt-level-hydr` |
| IDMT unseen-background-type transfer | 93.13% | `idmt-unseen-work_to_hydr`, `idmt-unseen-hydr_to_work` |
| Dongguan cross-material transfer | 94.61% | `dongguan-Iron_to_PE`, `dongguan-PE_to_Iron` |

IDMT seeds are 20260930 and 20261001 through 20261004. Dongguan seeds are 20261007 through 20261011. Use `setting/seed` as the run ID. The [run catalog](config/runs.json) gives each checkpoint hash, validation-selected epoch, data partition, and recipe. Model weights are stored with Git LFS.

## Evaluate from WAV files and retrain

Obtain the [IDMT-ISA-Compressed-Air](https://www.idmt.fraunhofer.de/en/publications/datasets/isa-compressed-air.html) or [Dongguan v1](https://zenodo.org/records/18631450) dataset from its provider. Point `--data-root` to the directory above the relative WAV paths listed in `config/idmt_recordings.json` or `config/dongguan_recordings.json`. For IDMT this directory contains the `tubeleak`, `ventleak`, and `ventlow` folders. Preserve the category directories for Dongguan. The frozen manifests contain the original sample-level offsets and train/validation/evaluation partitions. Input stays at 48 kHz for IDMT and 8 kHz for Dongguan.

```bash
python evaluate.py --data-root /path/to/idmt --run idmt-unseen-work_to_hydr/20260930 --device cuda
python train.py --data-root /path/to/idmt --run idmt-unseen-work_to_hydr/20260930 --device cuda --output runs/work_to_hydr-20260930
python evaluate.py --data-root /path/to/idmt --run idmt-unseen-work_to_hydr/20260930 --device cuda --checkpoint runs/work_to_hydr-20260930/model.pt
```

Training uses eight epochs, batch size 32, two windows per recording per epoch in the original saved order, and the joint classification and shape-prototype loss. It selects the earliest minimum validation BCE. IDMT level transfer uses AdamW at 0.001. IDMT unseen-type transfer uses 0.0003 for the backbone and 0.001 for the correction branch. Dongguan uses 0.001 for Iron to PE and 0.0003 for PE to Iron.

Using `--device cuda` enables BF16 autocast in the shared encoder by default. CPU evaluation uses FP32. Replay recovers the exact archived aggregates. Retraining and live inference may depend on hardware and library kernels. The smoke test checks all frozen checkpoint files and schedules, exercises each direction, trains one synthetic batch, reloads the resulting weights, and verifies five paper AUROCs. Supply `--idmt-root /path/to/idmt --dongguan-root /path/to/dongguan` to also compare representative WAV predictions with archived probabilities.

## Attribution

The tokenizer and shared encoder use [UniShape](https://github.com/ZLiu21/UniShape) by Liu et al. ([AAAI 2026](https://doi.org/10.1609/aaai.v40i28.39574)). The frontend follows the project's adaptation of [ClassBD](https://doi.org/10.1016/j.ymssp.2024.111750) by Liao et al. The UniShape sources and initializer are obtained from the original authors. The datasets retain their providers' terms.

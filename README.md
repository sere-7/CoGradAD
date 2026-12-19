# CoGradAD

[简体中文](README_zh-CN.md)

## ⚙️ Setup

Use Python 3.12 and Bash. Run all commands from the project root. For GPU support, first install [PyTorch 2.9.1 and torchvision 0.24.1](https://pytorch.org/get-started/previous-versions/#v291) for your CUDA version.

```bash
python -m pip install -r requirements.txt
```

## 📦 Pretrained weights

**This repository does not include pretrained weights.** Download the weights for your chosen backbone before training or evaluation. CoGradAD loads weights locally and prints the download link and expected path if a file is missing.

### CLIP (default)

Create a `weights/` directory in the project root. Download [OpenAI CLIP ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt) (934 MB) and save it as `weights/ViT-L-14-336px.pt`.

If you already have the file elsewhere, set `MODEL_PATH` in the run script to its path. CLIP does not require Transformers.

### DINOv2 (optional)

Choose a model and place `config.json` and `model.safetensors` from the same revision directly in its directory.

| `BACKBONE_TYPE` | Model files | Local directory |
| --- | --- | --- |
| `dinov2` | [DINOv2 ViT-L/14](https://huggingface.co/facebook/dinov2-large/tree/main) | `weights/dinov2-large/` |
| `dinov2_registers` | [DINOv2 ViT-L/14 with registers](https://huggingface.co/facebook/dinov2-with-registers-large/tree/main) | `weights/dinov2-with-registers-large/` |

Install [Transformers](https://huggingface.co/docs/transformers/en/installation) to load the local weights.

```bash
python -m pip install "transformers>=4.48,<5"
```

Set `BACKBONE_TYPE` in the run script to the corresponding value above. Leave `MODEL_PATH` empty for the listed directory or specify a custom local directory.

## 🗂️ Dataset preparation

### Dataset root

Metadata generation, training and evaluation share `data_root` in [config.ini](config.ini). Paths can be absolute or relative to the project root.

```ini
[paths]
data_root = ./data
```

Prepare only the datasets used in the experiment.

```text
data/
├── Mvtec/
├── Mvtec2/
├── VisA/
├── MPDD/
├── BTech_Dataset_transformed/
├── DAGM/
├── DTD-Synthetic/
└── Real-IAD/
```

### Directory mapping

For a dataset at `/mnt/datasets/visa/`, set `data_root = /mnt/datasets` and edit `DATASET_DIRS` in [dataset_paths.py](generate_dataset_json/dataset_paths.py).

```diff
-    "visa": "VisA",
+    "visa": "visa",
```

**Change only the folder name on the right.** Keep the dataset ID on the left and continue using `TEST_DATASETS="visa"` in the script.

### Generate metadata

Run the command for each required dataset. Each command creates or overwrites `meta.json` in the dataset directory.

| Dataset | Dataset ID | Metadata command |
| --- | --- | --- |
| MVTec AD | `mvtec` | `python generate_dataset_json/mvtec.py` |
| MVTec AD 2 | `mvtec2` | `python generate_dataset_json/mvtec2.py` |
| VisA | `visa` | `python generate_dataset_json/visa.py` |
| MPDD | `mpdd` | `python generate_dataset_json/mpdd.py` |
| BTAD | `btad` | `python generate_dataset_json/btad.py` |
| DAGM | `DAGM` | `python generate_dataset_json/DAGM.py` |
| DTD-Synthetic | `DTD` | `python generate_dataset_json/DTD.py` |
| Real-IAD | `realiad` | `python generate_dataset_json/realiad.py` |

- **VisA** requires the [official split file](https://github.com/amazon-science/spot-diff/blob/main/split_csv/1cls.csv) at `split_csv/1cls.csv`.
- **DAGM** requires preprocessing for raw data. Place `DAGM_KaggleUpload/` under the dataset root and run `python generate_dataset_json/dagm-pre.py` to create `DAGM/` first.
- **Real-IAD** uses the official single-view split. Use `--json_root` to specify a separate split directory.

The `DATA_ROOT` environment variable overrides the shared root. The `--root` option sets the dataset directory for a single metadata command.

## 🧪 Training and evaluation

Training takes **less than 5 minutes** on a single NVIDIA GeForce RTX 4090, excluding evaluation.

By default, [run_mvtec.sh](run_mvtec.sh) and [run_visa.sh](run_visa.sh) save `final.pth` after training, then automatically load it and evaluate each target dataset in sequence.

**Select the script by training dataset** and edit its `Run settings` section.

| Training dataset | Command | Default evaluation datasets |
| --- | --- | --- |
| MVTec AD | `bash run_mvtec.sh` | VisA, BTAD, MPDD, DAGM, DTD-Synthetic |
| VisA | `bash run_visa.sh` | MVTec AD |

Training uses the source dataset’s `test` split, which contains normal images and anomalous images with masks. For cross-dataset evaluation, exclude the source from `TEST_DATASETS`.

> Full Real-IAD evaluation takes considerable time. We recommend using the [standalone evaluation script](#standalone-real-iad-evaluation) and leaving `realiad` out of `TEST_DATASETS` in both `run_mvtec.sh` and `run_visa.sh`.

### Train and evaluate (default)

The example below uses MVTec AD → VisA. Separate multiple [dataset IDs](#generate-metadata) with spaces, as in `"visa btad mvtec2"`.

```bash
RUN_TRAIN=1
RUN_TEST=1
TEST_DATASETS="visa"
RUN_TIMESTAMP=""
```

### Train only

This mode uses the pretrained backbone and the source dataset. It saves the detector checkpoint and training log.

```bash
RUN_TRAIN=1
RUN_TEST=0
RUN_TIMESTAMP=""
```

### Evaluate only

Use the same pretrained backbone weights you used for training. The detector checkpoint (`final.pth`) does not include them.

For `runs/mvtec_20260115_143000/final.pth`, copy the run timestamp into `run_mvtec.sh` as shown below, then run `bash run_mvtec.sh`.

```bash
RUN_TRAIN=0
RUN_TEST=1
TEST_DATASETS="visa"
RUN_TIMESTAMP="20260115_143000"
```

### Standalone Real-IAD evaluation

[test_realiad.sh](test_realiad.sh) evaluates an existing checkpoint on Real-IAD only, without retraining.

1. Run `python generate_dataset_json/realiad.py` if the dataset has no `meta.json` yet.
2. Set the checkpoint path in the script, for example `CHECKPOINT_PATH="runs/mvtec_20260115_143000/final.pth"`.
3. Run the following command from the project root.

```bash
bash test_realiad.sh
```

By default, the script evaluates all categories and appends results to `log.txt` beside `final.pth`. Set `CATEGORIES` to a space-separated list of category names to evaluate a subset. Use `RESULT_ROOT` for a separate log directory.

### Outputs

Each training run writes two files to `runs/<source>_<timestamp>/`.

- `final.pth` stores the detector weights and configuration.
- `log.txt` records the final training loss. Each evaluation appends the same table shown in the terminal, including per-category metrics and macro averages.

Metrics are percentages. A dash indicates an unavailable or skipped metric.

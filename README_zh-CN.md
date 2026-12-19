# CoGradAD

[English](README.md)

## ⚙️ 环境配置

使用 Python 3.12 和 Bash，所有命令均在项目根目录执行。GPU 环境下，先安装与 CUDA 匹配的 [PyTorch 2.9.1 和 torchvision 0.24.1](https://pytorch.org/get-started/previous-versions/#v291)。

```bash
python -m pip install -r requirements.txt
```

## 📦 预训练权重

**本仓库不包含预训练权重。** 训练或评测前，请下载所选骨干网络的权重。CoGradAD 仅从本地加载权重，文件缺失时会提示下载链接和存放路径。

### CLIP（默认）

在项目根目录下创建 `weights/` 目录，下载 [OpenAI CLIP ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)（934 MB），保存为 `weights/ViT-L-14-336px.pt`。

如果权重文件已保存在其他位置，可将运行脚本中的 `MODEL_PATH` 设为该文件的路径。使用 CLIP 无需安装 Transformers。

### DINOv2（可选）

从下表选择模型，将同一版本的 `config.json` 和 `model.safetensors` 直接放入对应目录。

| `BACKBONE_TYPE` | 模型文件 | 本地目录 |
| --- | --- | --- |
| `dinov2` | [DINOv2 ViT-L/14](https://huggingface.co/facebook/dinov2-large/tree/main) | `weights/dinov2-large/` |
| `dinov2_registers` | [DINOv2 ViT-L/14（带寄存器标记）](https://huggingface.co/facebook/dinov2-with-registers-large/tree/main) | `weights/dinov2-with-registers-large/` |

安装 [Transformers](https://huggingface.co/docs/transformers/en/installation) 以读取本地权重。

```bash
python -m pip install "transformers>=4.48,<5"
```

在运行脚本中将 `BACKBONE_TYPE` 设为表中对应值。`MODEL_PATH` 留空时使用表中目录，也可指定其他本地目录。

## 🗂️ 数据集准备

### 根目录

元数据生成、训练和评测共用 [config.ini](config.ini) 中的 `data_root`。支持绝对路径和相对于项目根目录的路径。

```ini
[paths]
data_root = ./data
```

仅需准备本次实验涉及的数据集。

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

### 目录映射

若本地路径为 `/mnt/datasets/visa/`，设置 `data_root = /mnt/datasets`，并修改 [dataset_paths.py](generate_dataset_json/dataset_paths.py) 中的 `DATASET_DIRS`。

```diff
-    "visa": "VisA",
+    "visa": "visa",
```

**仅修改右侧目录名，保留左侧数据集标识。** 脚本中仍使用 `TEST_DATASETS="visa"`。

### 生成元数据

按需执行下表中的命令。每次执行都会在对应数据集目录生成或覆盖 `meta.json`。

| 数据集 | 脚本中的标识 | 生成命令 |
| --- | --- | --- |
| MVTec AD | `mvtec` | `python generate_dataset_json/mvtec.py` |
| MVTec AD 2 | `mvtec2` | `python generate_dataset_json/mvtec2.py` |
| VisA | `visa` | `python generate_dataset_json/visa.py` |
| MPDD | `mpdd` | `python generate_dataset_json/mpdd.py` |
| BTAD | `btad` | `python generate_dataset_json/btad.py` |
| DAGM | `DAGM` | `python generate_dataset_json/DAGM.py` |
| DTD-Synthetic | `DTD` | `python generate_dataset_json/DTD.py` |
| Real-IAD | `realiad` | `python generate_dataset_json/realiad.py` |

- **VisA** 依赖[官方划分文件](https://github.com/amazon-science/spot-diff/blob/main/split_csv/1cls.csv) `split_csv/1cls.csv`。
- **DAGM** 原始数据放在根目录下的 `DAGM_KaggleUpload/`。先运行 `python generate_dataset_json/dagm-pre.py` 生成 `DAGM/`。
- **Real-IAD** 使用官方单视角划分。可通过 `--json_root` 指定划分文件目录。

环境变量 `DATA_ROOT` 可临时覆盖根目录。`--root` 仅指定单次元数据生成所用的数据集目录。

## 🧪 训练与评测

在单张 NVIDIA GeForce RTX 4090 上，训练耗时**不到 5 分钟**（不含评测）。

[run_mvtec.sh](run_mvtec.sh) 和 [run_visa.sh](run_visa.sh) 默认在训练结束后保存 `final.pth`，随即加载该权重并依次评测目标数据集。

**根据训练数据集选择脚本**，在脚本的 `Run settings` 中设置运行模式。

| 训练数据集 | 运行命令 | 默认评测数据集 |
| --- | --- | --- |
| MVTec AD | `bash run_mvtec.sh` | VisA、BTAD、MPDD、DAGM、DTD-Synthetic |
| VisA | `bash run_visa.sh` | MVTec AD |

训练使用源数据集的 `test` 划分，其中包含正常图像和带掩码的异常图像。跨数据集评测时，`TEST_DATASETS` 应排除源数据集。

> Real-IAD 全量评测耗时较长，不建议将 `realiad` 加入 `run_mvtec.sh` 或 `run_visa.sh` 的 `TEST_DATASETS`。建议使用[独立评测脚本](#单独评测-real-iad)。

### 训练并评测（默认）

以 MVTec AD → VisA 为例。多个[数据集标识](#生成元数据)用空格分隔，如 `"visa btad mvtec2"`。

```bash
RUN_TRAIN=1
RUN_TEST=1
TEST_DATASETS="visa"
RUN_TIMESTAMP=""
```

### 仅训练

准备好预训练权重后，只需提供源数据集。训练结束后保存检测器权重和日志。

```bash
RUN_TRAIN=1
RUN_TEST=0
RUN_TIMESTAMP=""
```

### 仅评测

评测时需使用与训练时相同的预训练权重。检测器检查点 `final.pth` 不包含骨干网络的预训练权重。

以 `runs/mvtec_20260115_143000/final.pth` 为例，在 `run_mvtec.sh` 中填写原训练目录的时间戳，再运行 `bash run_mvtec.sh`。

```bash
RUN_TRAIN=0
RUN_TEST=1
TEST_DATASETS="visa"
RUN_TIMESTAMP="20260115_143000"
```

### 单独评测 Real-IAD

[test_realiad.sh](test_realiad.sh) 仅评测 Real-IAD，无需重新训练。

1. 运行 `python generate_dataset_json/realiad.py` 生成元数据。已有 `meta.json` 可跳过。
2. 在脚本中填写权重路径，例如 `CHECKPOINT_PATH="runs/mvtec_20260115_143000/final.pth"`。
3. 在项目根目录执行以下命令。

```bash
bash test_realiad.sh
```

默认评测全部类别，结果追加到 `final.pth` 同目录的 `log.txt`。如需评测部分类别，在 `CATEGORIES` 中填写以空格分隔的类别名。可通过 `RESULT_ROOT` 单独指定日志目录。

### 输出

每次训练在 `runs/<source>_<timestamp>/` 下生成两个文件。

- `final.pth` 保存检测器权重及配置。
- `log.txt` 记录最终训练损失，并追加与终端一致的评测表格，包含各类别指标和宏平均值。

指标以百分数表示，`-` 表示不可用或未计算。

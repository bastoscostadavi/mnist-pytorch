# MNIST + PyTorch

A minimal playground for training and evaluating a small convolutional network on the MNIST handwritten digit dataset using PyTorch.

## Setup

1. Create/activate a virtual environment (optional but recommended).
2. Install the dependencies:

```bash
pip install torch torchvision matplotlib
```

## Download the dataset

The scripts expect the MNIST files to live under `data/`. Download them once with:

```bash
python - <<'PY'
from torchvision import datasets

datasets.MNIST(root="data", train=True, download=True)
datasets.MNIST(root="data", train=False, download=True)
PY
```

The `data/` folder is ignored by git so large binaries never end up in your commits.

## Training

Train the CNN from `src/model.py` and save a checkpoint:

```bash
PYTHONPATH=src python src/train.py \
  --data-dir data \
  --epochs 5 \
  --batch-size 64 \
  --lr 1e-3 \
  --device cpu \
  --save-path checkpoints/mnist_cnn.pt
```

Omit `--device` to auto-select MPS/CUDA when available. Checkpoints are written to `checkpoints/` (also git-ignored).

## Evaluation

Evaluate any saved checkpoint on the MNIST test split:

```bash
PYTHONPATH=src python src/eval.py \
  --data-dir data \
  --ckpt checkpoints/mnist_cnn.pt
```

The script prints test loss/accuracy.

## Visualize predictions

Inspect a single test example and optionally see the class probabilities:

```bash
PYTHONPATH=src python visualize.py \
  --data-dir data \
  --ckpt checkpoints/mnist_cnn.pt \
  --idx 123 \
  --show-probs
```

A Matplotlib window will show the digit plus the model's prediction.

## Project layout

```
.
├── src/
│   ├── model.py      # MLP + SmallCNN definitions
│   ├── train.py      # Training loop + checkpoint saving
│   └── eval.py       # Test-set evaluation
├── visualize.py      # Helper for plotting predictions
├── checkpoints/      # Saved weights (ignored)
└── data/             # MNIST dataset files (ignored)
```

Feel free to tweak the architecture or hyperparameters and rerun the training script.

import argparse
import math

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from src.model import SmallCNN  # run with: PYTHONPATH=src python visualize_featuremaps.py ...


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def get_device(requested=None):
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def plot_feature_maps(feat: torch.Tensor, max_maps=32, title=""):
    """
    feat: [1, C, H, W]
    """
    feat = feat.squeeze(0)  # [C, H, W]
    C, H, W = feat.shape
    n = min(C, max_maps)
    cols = int(math.sqrt(n))
    rows = math.ceil(n / cols)

    plt.figure(figsize=(cols * 2, rows * 2))
    for i in range(n):
        ax = plt.subplot(rows, cols, i + 1)
        fm = feat[i].detach().cpu()

        # Normalize each feature map for display
        fm = fm - fm.min()
        if fm.max() > 0:
            fm = fm / fm.max()

        ax.imshow(fm, cmap="gray")
        ax.set_title(str(i), fontsize=8)
        ax.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mnist_cnn.pt")
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--layer", choices=["conv1", "conv2"], default="conv1")
    parser.add_argument("--max-maps", type=int, default=32)
    args = parser.parse_args()

    device = get_device(args.device)
    print("Using device:", device)

    # Load one MNIST test sample with same normalization as training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    test_ds = datasets.MNIST(root=args.data_dir, train=False, download=False, transform=transform)
    x, y = test_ds[args.idx]
    x = x.unsqueeze(0).to(device)  # [1,1,28,28]

    # Load model
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # Register hook to capture activations
    activations = {}

    def hook_fn(name):
        def _hook(module, inp, out):
            activations[name] = out.detach()
        return _hook

    # In our SmallCNN, features is: [conv1, relu, pool, conv2, relu, pool]
    conv1 = model.features[0]
    conv2 = model.features[3]

    h1 = conv1.register_forward_hook(hook_fn("conv1"))
    h2 = conv2.register_forward_hook(hook_fn("conv2"))

    # Forward pass (hooks will fill activations)
    logits = model(x)
    pred = int(logits.argmax(dim=1).item())

    # Remove hooks (good practice)
    h1.remove()
    h2.remove()

    feat = activations[args.layer]  # [1, C, H, W]
    title = f"Layer: {args.layer} | true={y} pred={pred} | feat shape={tuple(feat.shape)}"
    plot_feature_maps(feat, max_maps=args.max_maps, title=title)


if __name__ == "__main__":
    main()

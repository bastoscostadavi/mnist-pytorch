import argparse

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# If your model.py lives in src/ and you run with PYTHONPATH=src:
from src.model import SmallCNN


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def get_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def denormalize(x: torch.Tensor) -> torch.Tensor:
    # x: [1, 28, 28] normalized
    return (x * MNIST_STD + MNIST_MEAN).clamp(0.0, 1.0)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mnist_cnn.pt")
    parser.add_argument("--idx", type=int, default=0, help="Index in the MNIST test set")
    parser.add_argument("--device", type=str, default=None, help="cpu | mps | cuda")
    parser.add_argument("--show-probs", action="store_true", help="Print class probabilities")
    args = parser.parse_args()

    device = get_device(args.device)
    print("Using device:", device)

    # Same transform used in training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])

    test_ds = datasets.MNIST(root=args.data_dir, train=False, download=False, transform=transform)

    if not (0 <= args.idx < len(test_ds)):
        raise ValueError(f"--idx must be in [0, {len(test_ds)-1}]")

    x, y = test_ds[args.idx]            # x: [1,28,28], y: int
    x_batch = x.unsqueeze(0).to(device) # [1,1,28,28]

    # Load model
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    logits = model(x_batch)             # [1,10]
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()  # [10]
    pred = int(probs.argmax().item())
    conf = float(probs[pred].item())

    if args.show_probs:
        print("Probabilities:")
        for i, p in enumerate(probs.tolist()):
            print(f"  {i}: {p:.4f}")

    # Plot image + prediction
    img = denormalize(x).squeeze(0).cpu().numpy()

    plt.figure()
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.title(f"True: {y} | Pred: {pred} (p={conf:.3f})")
    plt.show()


if __name__ == "__main__":
    main()
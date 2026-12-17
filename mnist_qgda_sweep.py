"""Sweep fixed q on MNIST and measure support rejection on both test sets.

Uses the convolutional encoder and regularized Fenchel–Young objective from
MNIST_QGDA_FY.ipynb. Run with --help to see the experiment settings.
"""

import argparse
import json
import math
from pathlib import Path
from random import SystemRandom
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from qgda import QGaussianRegFYLoss, SimplexQGaussianHead


EMBED_DIM = 9
SIMPLEX_EDGE = 4.0
CF_SLICES = 256
CF_POINTS = 65
LEARNING_RATE = 1e-3


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(256, EMBED_DIM)

    def forward(self, x):
        return self.projection(self.features(x).flatten(1))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--q", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 0.9],
                        help="Distinct fixed q values below 1")
    repeats = parser.add_mutually_exclusive_group()
    repeats.add_argument("--runs", type=int, default=5, help="Random seeds shared across q values")
    repeats.add_argument("--seeds", nargs="+", type=int, help="Reuse a list of recorded seeds")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs per run")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--eval-batch-size", type=int, default=1024, help="Test batch size")
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers")
    parser.add_argument("--q-weight", type=float, default=0.1, help="CF regularization weight")
    parser.add_argument("--device", default="auto", help="PyTorch device or auto to prefer CUDA")
    parser.add_argument("--data-dir", type=Path, help="Dataset root, otherwise search local caches")
    parser.add_argument("--output", type=Path, default=Path("mnist_qgda_sweep.json"),
                        help="Path for a new JSON results file")
    args = parser.parse_args()
    if any(not math.isfinite(q) or q >= 1 for q in args.q) or len(set(args.q)) != len(args.q):
        parser.error("--q must contain distinct finite values below 1")
    if min(args.runs, args.epochs, args.batch_size, args.eval_batch_size) < 1 or args.workers < 0:
        parser.error("--runs, --epochs and batch sizes must be positive, and --workers nonnegative")
    if not math.isfinite(args.q_weight) or args.q_weight < 0:
        parser.error("--q-weight must be finite and nonnegative")
    if args.seeds is not None and (
        len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds)
    ):
        parser.error("--seeds must contain distinct integers in [0, 2**32)")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    return args


def dataset_root(name, override):
    if override is not None:
        return override.resolve()
    project = Path(__file__).resolve().parent
    local = project / "data"
    roots = (local, project.parent / "lda" / "data", project.parent / "simplex-lda" / "data")
    return next((root for root in roots if (root / name).is_dir()), local)


def train(encoder, head, loader, criterion, device, epochs):
    optimizer = torch.optim.Adam(encoder.parameters(), lr=LEARNING_RATE)
    encoder.train()
    losses = []
    step = 0
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for batch, (images, labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head, encoder(images), labels, step=step)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {batch}")
            loss.backward()
            optimizer.step()
            loss_sum += loss_value * len(labels)
            step += 1
        losses.append(loss_sum / len(loader.dataset))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  Epoch {epoch}/{epochs}  training loss {losses[-1]:.6f}", flush=True)
    return losses


@torch.inference_mode()
def evaluate(encoder, head, loader, device, *, in_distribution):
    encoder.eval()
    support_limit = -2 * head.tau()[0]
    distances, predictions, labels = [], [], []
    for images, targets in loader:
        embeddings = encoder(images.to(device, non_blocking=True))
        nearest_distance, nearest_class = head.mahalanobis(embeddings).min(dim=1)
        distances.append(nearest_distance.cpu())
        predictions.append(nearest_class.cpu())
        labels.append(targets)

    distances = torch.cat(distances)
    if not torch.isfinite(distances).all():
        raise RuntimeError("Non-finite embedding distances during evaluation")
    labels = torch.cat(labels)
    # Within support, uniform priors make the nearest center the density maximizer.
    # Test the support in distance space so floating-point density underflow
    # near q=1 does not cause spurious rejection.
    rejected = distances >= support_limit.cpu()
    n = len(labels)
    n_rejected = rejected.sum().item()
    n_accepted = n - n_rejected
    class_names = loader.dataset.classes
    totals = torch.bincount(labels, minlength=len(class_names)).tolist()
    rejected_totals = torch.bincount(labels[rejected], minlength=len(class_names)).tolist()
    metrics = {
        "num_examples": n,
        "num_rejected": n_rejected,
        "rejection_rate": n_rejected / n,
        "coverage": n_accepted / n,
        "per_class": [
            {"label": label, "class_name": name, "num_examples": total,
             "num_rejected": count, "rejection_rate": count / total if total else None}
            for label, (name, total, count) in enumerate(zip(class_names, totals, rejected_totals))
        ],
    }
    if in_distribution:
        n_correct = (torch.cat(predictions).eq(labels) & ~rejected).sum().item()
        metrics.update(
            num_correct=n_correct,
            accuracy=n_correct / n,
            covered_accuracy=n_correct / n_accepted if n_accepted else None,
        )
    return metrics, distances


def ood_auroc(id_distances, ood_distances):
    """Probability an OOD sample ranks farther from the closest center, with half credit for ties."""
    distances, bins = torch.unique(torch.cat((id_distances, ood_distances)), sorted=True, return_inverse=True)
    n_id, n_ood = len(id_distances), len(ood_distances)
    id_counts = torch.bincount(bins[:n_id], minlength=len(distances))
    ood_counts = torch.bincount(bins[n_id:], minlength=len(distances))
    id_below_plus_half_ties = id_counts.cumsum(0) - id_counts.double() / 2
    return (ood_counts * id_below_plus_half_ties).sum().item() / (n_id * n_ood)


def run_trial(q, seed, train_data, id_loader, ood_loader, device, args):
    torch.manual_seed(seed)
    encoder = Encoder().to(device)
    head = SimplexQGaussianHead(len(train_data.classes), EMBED_DIM, s=SIMPLEX_EDGE, q=q).to(device)
    head.prior_logits.requires_grad_(False)
    criterion = QGaussianRegFYLoss(
        EMBED_DIM, q=q, q_weight=args.q_weight, num_slices=CF_SLICES, num_points=CF_POINTS, seed=seed,
    ).to(device)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )
    losses = train(encoder, head, train_loader, criterion, device, args.epochs)
    id_metrics, id_distances = evaluate(encoder, head, id_loader, device, in_distribution=True)
    ood_metrics, ood_distances = evaluate(encoder, head, ood_loader, device, in_distribution=False)
    return {
        "q": q,
        "seed": seed,
        "support_radius": head.support_radius.item(),
        "shape_variance": head.variance.item(),
        "moment_variance": head.moment_variance.item(),
        "train_loss_by_epoch": losses,
        "id": id_metrics,
        "ood": ood_metrics,
        "ood_auroc": ood_auroc(id_distances, ood_distances),
    }


def summarize(runs, q_values):
    summary = []
    for q in q_values:
        trials = [run for run in runs if run["q"] == q]
        if not trials:
            continue
        metrics = {
            "id_rejection_rate": [trial["id"]["rejection_rate"] for trial in trials],
            "ood_rejection_rate": [trial["ood"]["rejection_rate"] for trial in trials],
            "id_accuracy": [trial["id"]["accuracy"] for trial in trials],
            "ood_auroc": [trial["ood_auroc"] for trial in trials],
        }
        row = {"q": q, "completed_runs": len(trials)}
        for name, values in metrics.items():
            row[name] = {"mean": mean(values), "sample_std": stdev(values) if len(values) > 1 else None}
        summary.append(row)
    return summary


def write_checkpoint(path, results):
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)


def main():
    args = parse_args()
    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    ))
    seeds = args.seeds if args.seeds is not None else SystemRandom().sample(range(2**32), args.runs)
    mnist_root = dataset_root("MNIST", args.data_dir)
    fashion_root = dataset_root("FashionMNIST", args.data_dir)
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(mnist_root, train=True, transform=transform, download=True)
    id_data = datasets.MNIST(mnist_root, train=False, transform=transform, download=True)
    ood_data = datasets.FashionMNIST(fashion_root, train=False, transform=transform, download=True)
    loader_options = {
        "batch_size": args.eval_batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    id_loader = DataLoader(id_data, **loader_options)
    ood_loader = DataLoader(ood_data, **loader_options)
    results = {
        "config": {
            "q_values": args.q, "seeds": seeds, "runs_per_q": len(seeds), "epochs": args.epochs,
            "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
            "workers": args.workers, "device": str(device), "torch_version": torch.__version__,
            "embedding_dim": EMBED_DIM, "simplex_edge": SIMPLEX_EDGE, "class_priors": "uniform",
            "optimizer": "Adam", "learning_rate": LEARNING_RATE,
            "q_weight": args.q_weight, "cf_slices": CF_SLICES, "cf_points": CF_POINTS,
            "train_dataset": "MNIST train", "id_dataset": "MNIST test", "ood_dataset": "Fashion-MNIST test",
            "mnist_root": str(mnist_root), "fashion_mnist_root": str(fashion_root),
            "num_train_examples": len(train_data),
            "rejection_rule": "Outside all class supports, including points on their boundaries",
            "auroc_score": "Minimum squared Mahalanobis distance to a class center (higher is OOD)",
        },
        "runs": [],
        "summary": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Device {device} | Seeds {seeds} | Results {args.output}", flush=True)
    for q in args.q:
        for index, seed in enumerate(seeds, start=1):
            print(f"q={q}  run {index}/{len(seeds)}  seed={seed}", flush=True)
            trial = run_trial(q, seed, train_data, id_loader, ood_loader, device, args)
            results["runs"].append(trial)
            results["summary"] = summarize(results["runs"], args.q)
            write_checkpoint(args.output, results)
            print(f"  ID rejected {trial['id']['rejection_rate']:.2%} | "
                  f"OOD rejected {trial['ood']['rejection_rate']:.2%} | "
                  f"OOD AUROC {trial['ood_auroc']:.4f}", flush=True)


if __name__ == "__main__":
    main()

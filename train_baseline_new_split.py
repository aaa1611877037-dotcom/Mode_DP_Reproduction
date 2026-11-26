"""Train a random-initialized baseline on train/validation; resume by epoch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from profile_dynamic_model import count_parameters, profile_flops
from retrain_group_knee import cpu_state, get_rng_state, restore_rng_state
from utils.atomic_io import atomic_write
from utils.dataset_provenance import dataset_identity
from utils.train_utils import DEVICE, IMAGE_SIZE, evaluate, get_dataloaders, set_seed, train_one_epoch


def create_model(name):
    if name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 6)
    elif name == "mobilenetv3":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 6)
    elif name == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 6)
    else:
        raise ValueError(f"Unknown model {name}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("resnet50", "mobilenetv3", "densenet121"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs-this-run", type=int)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.epochs < 1 or args.lr <= 0 or (args.max_epochs_this_run is not None and args.max_epochs_this_run < 1):
        parser.error("Invalid seed, epoch count, learning rate or pause limit")
    provenance = dataset_identity(args.data_dir)
    config = {"model": args.model, "seed": args.seed, "epochs": args.epochs, "learning_rate": args.lr,
              "dataset_provenance": provenance, "initialization": "random; torchvision weights=None",
              "optimizer": "SGD without momentum or weight decay", "batch_size": 16, "image_size": IMAGE_SIZE,
              "best_policy": "highest validation accuracy; earliest epoch breaks accuracy ties",
              "data": "train and validation model evaluation only; test files hashed for provenance",
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(DEVICE),
                          "gpu": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None}}
    out = args.output_dir
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError(out)
    else:
        out.mkdir(parents=True, exist_ok=False)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=args.resume)
    latest, best_path, manifest_path = checkpoints / "latest.pth", checkpoints / "best_final.pth", out / "manifest.json"
    set_seed(args.seed)
    model = create_model(args.model).to(DEVICE)
    train, val = get_dataloaders(seed=args.seed, data_dir=args.data_dir)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    history, completed = [], 0
    best, best_state = None, None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["config"] != config:
            raise ValueError("Resume configuration, dataset or runtime differs")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"], train)
        history, completed, best, best_state = state["history"], state["completed_epochs"], state["best"], state["best_state"]

    def manifest(status, complexity=None):
        record = {"status": status, "config": config, "completed_epochs": completed, "history": history,
                  "best": best, "resume_checkpoint": str(latest),
                  "best_checkpoint": str(best_path) if status == "complete" else None, "complexity": complexity}
        atomic_write(manifest_path, lambda p: p.write_text(json.dumps(record, indent=2), encoding="utf-8"))

    manifest("running")
    stop_at = min(args.epochs, completed + args.max_epochs_this_run) if args.max_epochs_this_run else args.epochs
    for epoch in range(completed + 1, stop_at + 1):
        tloss, tacc = train_one_epoch(model, train, criterion, optimizer, DEVICE)
        vloss, vacc = evaluate(model, val, criterion, DEVICE)
        history.append({"epoch": epoch, "train_loss": tloss, "train_accuracy": tacc,
                        "validation_loss": vloss, "validation_accuracy": vacc})
        if best is None or vacc > best["validation_accuracy"]:
            best = {"epoch": epoch, "validation_accuracy": vacc, "validation_loss": vloss}
            best_state = cpu_state(model)
        completed = epoch
        state = {"config": config, "completed_epochs": completed, "history": history, "best": best,
                 "best_state": best_state, "state_dict": cpu_state(model),
                 "optimizer": optimizer.state_dict(), "rng": get_rng_state(train)}
        atomic_write(latest, lambda p: torch.save(state, p))
        manifest("running")
        print(f"{args.model} seed={args.seed} epoch={epoch}/{args.epochs} val={vacc:.4%} best={best['validation_accuracy']:.4%}", flush=True)
    if completed == args.epochs:
        model.load_state_dict(best_state)
        payload = {"config": config, "best": best, "state_dict": best_state}
        atomic_write(best_path, lambda p: torch.save(payload, p))
        _, flops = profile_flops(model, IMAGE_SIZE, DEVICE)
        manifest("complete", {"parameters": count_parameters(model), "flops": flops,
                               "convention": "per-image Conv2d and Linear; two operations per MAC; excludes BN, activation, pooling and bias"})
        print(f"Completed {args.model} seed={args.seed}", flush=True)
    else:
        manifest("paused")


if __name__ == "__main__":
    main()

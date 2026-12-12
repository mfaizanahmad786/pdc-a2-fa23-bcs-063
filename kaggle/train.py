"""PDC Assignment 2 (CSC334, Fall 2026) - FA23-BCS-063 - multi-GPU Food-101 training on Kaggle (GPU T4 x2).

Handles both cases of the assignment:
  * First run  (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50,
      1 epoch on 1 GPU (timed) + 15 epochs with nn.DataParallel on 2 GPUs (each timed),
      evaluate top-1 accuracy on test.txt, write /kaggle/working/model.pt and metrics.json.
  * Retrain run (model.pt exists): load it, train 5 epochs on the new batch rows
      + 30,000 random train.txt images with nn.DataParallel on 2 GPUs, evaluate on test.txt,
      write model.pt and metrics.json (gpus and train_minutes kept from the first run).
"""
import csv
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
ROLL = "fa23-bcs-063"
STUDENT_ID = "FA23-BCS-063"
SEED = 1234

FIRST_RUN_SINGLE_EPOCHS = 1
FIRST_RUN_MULTI_EPOCHS = 15
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA_TRAIN = 30000
BS_1GPU = 64
BS_2GPU = 128
NUM_WORKERS = 4

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- locating inputs
def walk_dirs(base, max_depth=6):
    """Yield directories under base without descending into Food-101 'images' folders."""
    base = Path(base)
    if not base.exists():
        return
    stack = [(base, 0)]
    while stack:
        d, depth = stack.pop()
        yield d
        if depth >= max_depth:
            continue
        try:
            children = [c for c in d.iterdir() if c.is_dir()]
        except PermissionError:
            continue
        for c in children:
            if c.name == "images":
                continue
            stack.append((c, depth + 1))


def find_food_root():
    for d in walk_dirs(INPUT):
        if (d / "meta" / "classes.txt").is_file() and (d / "images").is_dir():
            return d
    raise FileNotFoundError("Food-101 root (meta/classes.txt + images/) not found under /kaggle/input")


def find_batch_dir():
    for d in walk_dirs(INPUT):
        if (d / f"{ROLL}.json").is_file() and (d / "split.py").is_file():
            return d
    raise FileNotFoundError(f"batch dataset ({ROLL}.json + split.py) not found under /kaggle/input")


def find_checkpoint():
    """Return (model_path or None, metrics_path or None)."""
    dirs = list(walk_dirs(INPUT))
    ckpt_dirs = [d for d in dirs if "checkpoint" in d.name.lower()]
    for group in (ckpt_dirs, dirs):
        for d in group:
            if (d / "model.pt").is_file():
                m = d / "metrics.json"
                return d / "model.pt", (m if m.is_file() else None)
    return None, None


def load_split_module(batch_dir):
    spec = importlib.util.spec_from_file_location("split", str(batch_dir / "split.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_batch_csv(batch_dir):
    latest = batch_dir / "latest_batch.txt"
    if latest.is_file():
        name = latest.read_text().strip().splitlines()[0].strip() if latest.read_text().strip() else ""
        if name:
            # Jenkins writes the batch stem (e.g. "batch_01"); also accept "batch_01.csv"
            # or a path like "data/batch_01.csv".
            base = Path(name).name
            stem = base[:-4] if base.lower().endswith(".csv") else base
            for cand in (batch_dir / f"{stem}.csv", batch_dir / base):
                if cand.is_file():
                    return cand
            log(f"WARNING: latest_batch.txt names {name!r} but it is not in {batch_dir}")
    csvs = sorted(batch_dir.glob("batch_*.csv"), key=lambda p: (p.stat().st_mtime, p.name))
    if csvs:
        # prefer highest name (batch_01, batch_02, ...) then mtime
        return sorted(csvs, key=lambda p: p.name)[-1]
    return None


def read_batch_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = {k.strip().lower(): k for k in (reader.fieldnames or [])}
        id_col = fields.get("image_id")
        lab_col = fields.get("label")
        if id_col is None or lab_col is None:
            raise ValueError(f"batch csv must have columns image_id,label; got {reader.fieldnames}")
        for r in reader:
            iid = (r[id_col] or "").strip()
            lab = (r[lab_col] or "").strip()
            if iid and lab:
                if iid.endswith(".jpg"):
                    iid = iid[:-4]
                rows.append((iid, lab))
    return rows


# ---------------------------------------------------------------- data
class FoodDataset(Dataset):
    def __init__(self, samples, images_dir, transform):
        self.samples = samples  # list of (rel_path 'class/id', class_index)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        rel, y = self.samples[i]
        with Image.open(self.images_dir / f"{rel}.jpg") as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, y


train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def make_loader(samples, images_dir, transform, batch_size, shuffle):
    ds = FoodDataset(samples, images_dir, transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS,
                      pin_memory=True, drop_last=False, persistent_workers=NUM_WORKERS > 0,
                      prefetch_factor=2)


def build_model(num_classes=101, pretrained=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


# ---------------------------------------------------------------- train / eval
def train_one_epoch(model, loader, optimizer, scaler, criterion, device):
    model.train()
    total, loss_sum, correct = 0, 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        bs = y.size(0)
        total += bs
        loss_sum += loss.item() * bs
        correct += (out.argmax(1) == y).sum().item()
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def save_outputs(model, classes, metrics):
    state = {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()}
    torch.save({"state_dict": state, "classes": list(classes), "arch": "resnet50"}, WORK / "model.pt")
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("Saved", WORK / "model.pt", "and", WORK / "metrics.json")
    log("metrics.json =", json.dumps(metrics, indent=2))


def next_version(prev):
    try:
        n = int(str(prev).split("-")[-1])
        return f"build-{n + 1}"
    except Exception:
        return "build-2"


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True

    n_gpu = torch.cuda.device_count()
    log("=" * 70)
    log(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    log(f"GPU COUNT: {n_gpu}")
    for i in range(n_gpu):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    log("=" * 70)
    device = torch.device("cuda:0" if n_gpu > 0 else "cpu")

    log("Contents of /kaggle/input:")
    for d in walk_dirs(INPUT, max_depth=3):
        log("  ", d)

    food_root = find_food_root()
    batch_dir = find_batch_dir()
    ckpt_model, ckpt_metrics = find_checkpoint()
    log(f"Food-101 root      : {food_root}")
    log(f"Batch dataset dir  : {batch_dir}  -> {sorted(p.name for p in batch_dir.iterdir())}")
    log(f"Checkpoint model   : {ckpt_model}")
    log(f"Checkpoint metrics : {ckpt_metrics}")

    cfg = json.load(open(batch_dir / f"{ROLL}.json"))
    split_mod = load_split_module(batch_dir)
    train_ids, test_ids, _ = split_mod.split(cfg["seed"], str(food_root), cfg["train_frac"], cfg["test_frac"])
    classes = sorted(l.strip() for l in open(food_root / "meta" / "classes.txt") if l.strip())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    (WORK / "train.txt").write_text("\n".join(train_ids))
    (WORK / "test.txt").write_text("\n".join(test_ids))
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)} (seed={cfg['seed']})")

    images_dir = food_root / "images"
    test_samples = [(r, cls_to_idx[r.split("/")[0]]) for r in test_ids]
    test_loader = make_loader(test_samples, images_dir, test_tf, BS_2GPU * 2, shuffle=False)

    amp_enabled = device.type == "cuda"

    if ckpt_model is None:
        # ============================================================ FIRST RUN
        log("\n##### FIRST RUN: training ImageNet-pretrained ResNet-50 on train.txt #####")
        train_samples = [(r, cls_to_idx[r.split("/")[0]]) for r in train_ids]
        model = build_model(len(classes), pretrained=True).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        total_epochs = FIRST_RUN_SINGLE_EPOCHS + FIRST_RUN_MULTI_EPOCHS
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        one_gpu_times, two_gpu_times = [], []
        epoch = 0
        t_train0 = time.time()

        # ---- stage 1: single GPU (cuda:0), timed
        loader1 = make_loader(train_samples, images_dir, train_tf, BS_1GPU, shuffle=True)
        for _ in range(FIRST_RUN_SINGLE_EPOCHS):
            epoch += 1
            sync(); t0 = time.time()
            loss, acc = train_one_epoch(model, loader1, optimizer, scaler, criterion, device)
            sync(); dt = time.time() - t0
            one_gpu_times.append(dt)
            scheduler.step()
            log(f"[1 GPU ] epoch {epoch}/{total_epochs} loss={loss:.4f} train_acc={acc:.4f} "
                f"epoch_time={dt:.1f}s  SINGLE_GPU_EPOCH_SECONDS={dt:.1f}")
        del loader1

        # ---- stage 2: nn.DataParallel across all visible GPUs
        if n_gpu > 1:
            model = nn.DataParallel(model)
            log(f"Wrapped model in nn.DataParallel on {n_gpu} GPUs: {model.device_ids}")
        else:
            log("WARNING: only one GPU visible; continuing without DataParallel")
        loader2 = make_loader(train_samples, images_dir, train_tf, BS_2GPU if n_gpu > 1 else BS_1GPU, shuffle=True)
        best_acc = -1.0
        for k in range(FIRST_RUN_MULTI_EPOCHS):
            epoch += 1
            sync(); t0 = time.time()
            loss, acc = train_one_epoch(model, loader2, optimizer, scaler, criterion, device)
            sync(); dt = time.time() - t0
            two_gpu_times.append(dt)
            scheduler.step()
            te0 = time.time()
            test_acc = evaluate(model, test_loader, device)
            best_acc = max(best_acc, test_acc)
            log(f"[{n_gpu} GPU ] epoch {epoch}/{total_epochs} loss={loss:.4f} train_acc={acc:.4f} "
                f"test_top1={test_acc:.4f} epoch_time={dt:.1f}s eval_time={time.time() - te0:.1f}s "
                f"TWO_GPU_EPOCH_SECONDS={dt:.1f}")
        train_minutes = (time.time() - t_train0) / 60.0

        final_acc = evaluate(model, test_loader, device)
        one_gpu_sec = float(np.mean(one_gpu_times)) if one_gpu_times else None
        two_gpu_sec = float(np.mean(two_gpu_times)) if two_gpu_times else None
        log("=" * 70)
        log(f"FINAL test top-1 accuracy: {final_acc:.4f}")
        log(f"SINGLE_GPU_EPOCH_SECONDS={one_gpu_sec:.1f}")
        log(f"TWO_GPU_EPOCH_SECONDS(avg)={two_gpu_sec:.1f}")
        if one_gpu_sec and two_gpu_sec:
            log(f"SPEEDUP (1 GPU epoch / 2 GPU epoch) = {one_gpu_sec / two_gpu_sec:.3f}")
        log(f"TRAIN_MINUTES={train_minutes:.2f}  (total wall time incl. setup: {(time.time() - t_start) / 60:.2f} min)")
        log("=" * 70)

        metrics = {
            "accuracy": round(float(final_acc), 4),
            "model_version": "build-1",
            "trained_on_batch": "none",
            "gpus": int(n_gpu),
            "train_minutes": round(float(train_minutes), 2),
            "student_id": STUDENT_ID,
            "one_gpu_epoch_sec": round(one_gpu_sec, 1) if one_gpu_sec else None,
            "two_gpu_epoch_sec": round(two_gpu_sec, 1) if two_gpu_sec else None,
            "one_gpu_epoch_seconds_all": [round(t, 1) for t in one_gpu_times],
            "two_gpu_epoch_seconds_all": [round(t, 1) for t in two_gpu_times],
            "epochs": total_epochs,
        }
        save_outputs(model, classes, metrics)
        return

    # ================================================================ RETRAIN RUN
    log("\n##### RETRAIN RUN: fine-tuning saved model on new batch + 30k train.txt images #####")
    prev = {}
    if ckpt_metrics is not None:
        prev = json.load(open(ckpt_metrics))
    log("previous metrics:", json.dumps(prev))

    ckpt = torch.load(ckpt_model, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        saved_classes = ckpt.get("classes") or classes
    else:
        state = ckpt
        saved_classes = classes
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    model = build_model(len(saved_classes), pretrained=False)
    model.load_state_dict(state)
    model.to(device)
    if list(saved_classes) != list(classes):
        log("WARNING: saved class order differs from sorted classes.txt; using saved classes")
    classes = list(saved_classes)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    test_samples = [(r, cls_to_idx[r.split("/")[0]]) for r in test_ids]
    test_loader = make_loader(test_samples, images_dir, test_tf, BS_2GPU * 2, shuffle=False)

    batch_csv = find_batch_csv(batch_dir)
    if batch_csv is None:
        raise FileNotFoundError("retrain requested but no batch_*.csv found in the batch dataset")
    batch_rows = read_batch_csv(batch_csv)
    batch_name = batch_csv.stem
    log(f"batch file: {batch_csv.name} ({len(batch_rows)} rows) -> trained_on_batch={batch_name}")

    rng = random.Random(int(time.time()))
    extra = rng.sample(train_ids, min(RETRAIN_EXTRA_TRAIN, len(train_ids)))
    samples = []
    skipped = 0
    for iid, lab in batch_rows:
        if lab in cls_to_idx:
            samples.append((iid, cls_to_idx[lab]))
        else:
            skipped += 1
    samples += [(r, cls_to_idx[r.split("/")[0]]) for r in extra]
    log(f"retrain set: {len(batch_rows) - skipped} batch rows + {len(extra)} train.txt rows = {len(samples)}"
        + (f" (skipped {skipped} rows with unknown labels)" if skipped else ""))

    acc_before = evaluate(model, test_loader, device)
    log(f"test top-1 BEFORE retraining: {acc_before:.4f}")

    if n_gpu > 1:
        model = nn.DataParallel(model)
        log(f"Wrapped model in nn.DataParallel on {n_gpu} GPUs: {model.device_ids}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RETRAIN_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    loader = make_loader(samples, images_dir, train_tf, BS_2GPU if n_gpu > 1 else BS_1GPU, shuffle=True)

    t_rt0 = time.time()
    for e in range(1, RETRAIN_EPOCHS + 1):
        sync(); t0 = time.time()
        loss, acc = train_one_epoch(model, loader, optimizer, scaler, criterion, device)
        sync(); dt = time.time() - t0
        scheduler.step()
        test_acc = evaluate(model, test_loader, device)
        log(f"[{n_gpu} GPU ] retrain epoch {e}/{RETRAIN_EPOCHS} loss={loss:.4f} train_acc={acc:.4f} "
            f"test_top1={test_acc:.4f} epoch_time={dt:.1f}s TWO_GPU_EPOCH_SECONDS={dt:.1f}")
    final_acc = evaluate(model, test_loader, device)
    rt_minutes = (time.time() - t_rt0) / 60.0
    log("=" * 70)
    log(f"FINAL test top-1 accuracy after retrain: {final_acc:.4f} (before: {acc_before:.4f})")
    log(f"RETRAIN_MINUTES={rt_minutes:.2f} (total wall time incl. setup: {(time.time() - t_start) / 60:.2f} min)")
    log("=" * 70)

    metrics = dict(prev)
    metrics.update({
        "accuracy": round(float(final_acc), 4),
        "model_version": next_version(prev.get("model_version", "build-1")),
        "trained_on_batch": batch_name,
        "gpus": prev.get("gpus", int(n_gpu)),
        "train_minutes": prev.get("train_minutes"),
        "student_id": STUDENT_ID,
        "retrain_minutes": round(rt_minutes, 2),
        "accuracy_before_retrain": round(float(acc_before), 4),
    })
    if metrics["train_minutes"] is None:
        metrics["train_minutes"] = round(rt_minutes, 2)
    save_outputs(model, classes, metrics)


if __name__ == "__main__":
    main()

"""PDC Assignment 2 (CSC334, Fall 2026) - FA23-BCS-063 - multi-GPU Food-101 training on Kaggle (GPU T4 x2).

Handles both cases of the assignment:
  * First run  (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50.
      Epoch 1 on 1 GPU (cuda:0, timed) -> weights saved to /tmp/ep1_state.pt ->
      14 more epochs (2..15) with PyTorch DistributedDataParallel on 2 GPUs (each timed) ->
      ONE evaluation on test.txt at the end -> /kaggle/working/model.pt and metrics.json.
  * Retrain run (model.pt exists): load it, 5 epochs with DDP on 2 GPUs on the new batch rows
      + 30,000 random train.txt images, evaluate once on test.txt, write model.pt and metrics.json
      (gpus and train_minutes kept from the first run).

Launch: Kaggle runs this script directly; the parent process prepares the data lists and launches
the DDP workers with torch.multiprocessing.spawn (nccl).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import csv
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import models, transforms

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
ROLL = "fa23-bcs-063"
STUDENT_ID = "FA23-BCS-063"
SEED = 1234

FIRST_RUN_DDP_EPOCHS = 14          # epochs 2..15 (epoch 1 runs on a single GPU)
TOTAL_FIRST_RUN_EPOCHS = 1 + FIRST_RUN_DDP_EPOCHS
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA_TRAIN = 30000
BS_PER_GPU = 64                    # 64 per GPU -> 128 effective on 2 GPUs
WORKERS_PER_RANK = 2

EP1_STATE = "/tmp/ep1_state.pt"
JOB_FILE = "/tmp/pdc_job.json"
RESULT_FILE = "/tmp/pdc_ddp_result.json"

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
        txt = latest.read_text().strip()
        name = txt.splitlines()[0].strip() if txt else ""
        if name:
            # Jenkins writes the batch stem (e.g. "batch_01"); also accept "batch_01.csv"
            # or a path like "data/batch_01.csv".
            base = Path(name).name
            stem = base[:-4] if base.lower().endswith(".csv") else base
            for cand in (batch_dir / f"{stem}.csv", batch_dir / base):
                if cand.is_file():
                    return cand
            log(f"WARNING: latest_batch.txt names {name!r} but it is not in {batch_dir}")
    csvs = sorted(batch_dir.glob("batch_*.csv"))
    if csvs:
        return csvs[-1]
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


def load_checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
        classes = ckpt.get("classes")
    else:
        state, classes = ckpt, None
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    return state, classes


# ---------------------------------------------------------------- data
class FoodDataset(Dataset):
    def __init__(self, samples, images_dir, transform):
        self.samples = samples  # list of [rel_path 'class/id', class_index]
        self.images_dir = str(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        rel, y = self.samples[i]
        with Image.open(os.path.join(self.images_dir, rel + ".jpg")) as im:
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


def make_loader(samples, images_dir, transform, batch_size, train, rank=0, world=1):
    ds = FoodDataset(samples, images_dir, transform)
    sampler = None
    if world > 1:
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=train,
                                     drop_last=False, seed=SEED)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=(train and sampler is None), sampler=sampler,
                        num_workers=WORKERS_PER_RANK, pin_memory=True, drop_last=False,
                        persistent_workers=WORKERS_PER_RANK > 0, prefetch_factor=4)
    return loader, sampler


def build_model(num_classes=101, pretrained=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------------------------------------------------------------- train / eval
def train_one_epoch(model, loader, optimizer, scaler, criterion, device):
    model.train()
    total, loss_sum, correct = 0, 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        bs = y.size(0)
        total += bs
        loss_sum += loss.detach().float() * bs
        correct += (out.detach().argmax(1) == y).sum()
    return float(loss_sum) / max(total, 1), float(correct) / max(total, 1), total


@torch.no_grad()
def evaluate(model, loader, device, rank=0, world=1):
    model.eval()
    stats = torch.zeros(2, device=device)  # correct, total
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
        stats[0] += (out.argmax(1) == y).sum()
        stats[1] += y.size(0)
    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return float(stats[0] / stats[1].clamp(min=1))


def save_outputs(state, classes, metrics):
    state = {k: v.detach().cpu() for k, v in state.items()}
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


# ---------------------------------------------------------------- single-GPU epoch 1
def run_single_gpu_epoch(job):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    classes = job["classes"]
    model = build_model(len(classes), pretrained=True).to(device).to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_FIRST_RUN_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader, _ = make_loader(job["train_samples"], job["images_dir"], train_tf, BS_PER_GPU, train=True)

    sync(); t0 = time.time()
    loss, acc, n = train_one_epoch(model, loader, optimizer, scaler, criterion, device)
    sync(); dt = time.time() - t0
    scheduler.step()
    log(f"[1 GPU ] epoch 1/{TOTAL_FIRST_RUN_EPOCHS} loss={loss:.4f} train_acc={acc:.4f} "
        f"epoch_time={dt:.1f}s  SINGLE_GPU_EPOCH_SECONDS={dt:.1f}")
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }, EP1_STATE)
    del model, optimizer, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dt


# ---------------------------------------------------------------- DDP worker
def ddp_worker(rank, world, job):
    is_dist = world > 1
    if is_dist:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29500"
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=world)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    main = rank == 0

    def rlog(*a):
        if main:
            log(*a)

    classes = job["classes"]
    mode = job["mode"]
    model = build_model(len(classes), pretrained=False)

    if mode == "first":
        ep1 = torch.load(EP1_STATE, map_location="cpu", weights_only=False)
        model.load_state_dict(ep1["state_dict"])
    else:
        state, _ = load_checkpoint_state(job["ckpt_model"])
        model.load_state_dict(state)
    model = model.to(device).to(memory_format=torch.channels_last)
    if is_dist:
        model = DDP(model, device_ids=[rank], output_device=rank)
    core = model.module if is_dist else model

    if mode == "first":
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_FIRST_RUN_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        optimizer.load_state_dict(ep1["optimizer"])
        scheduler.load_state_dict(ep1["scheduler"])
        scaler.load_state_dict(ep1["scaler"])
        epochs = FIRST_RUN_DDP_EPOCHS
        epoch_offset = 1
        total_epochs = TOTAL_FIRST_RUN_EPOCHS
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=RETRAIN_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        epochs = RETRAIN_EPOCHS
        epoch_offset = 0
        total_epochs = RETRAIN_EPOCHS

    loader, sampler = make_loader(job["train_samples"], job["images_dir"], train_tf, BS_PER_GPU,
                                  train=True, rank=rank, world=world)
    rlog(f"DDP world size: {world} | batch per GPU: {BS_PER_GPU} (effective {BS_PER_GPU * world}) | "
         f"workers per rank: {WORKERS_PER_RANK} | train samples: {len(job['train_samples'])}")

    times = []
    t_loop0 = time.time()
    for e in range(epochs):
        if sampler is not None:
            sampler.set_epoch(e)
        if is_dist:
            dist.barrier()
        sync(); t0 = time.time()
        loss, acc, n = train_one_epoch(model, loader, optimizer, scaler, criterion, device)
        sync()
        if is_dist:
            dist.barrier()
        dt = time.time() - t0
        times.append(dt)
        scheduler.step()
        ep = epoch_offset + e + 1
        tag = f"[{world} GPU DDP]" if mode == "first" else f"[{world} GPU DDP retrain]"
        rlog(f"{tag} epoch {ep}/{total_epochs} loss={loss:.4f} train_acc={acc:.4f} "
             f"epoch_time={dt:.1f}s TWO_GPU_EPOCH_SECONDS={dt:.1f}")
    loop_sec = time.time() - t_loop0

    # ---- single evaluation on test.txt at the end (distributed across the GPUs)
    te0 = time.time()
    test_loader, _ = make_loader(job["test_samples"], job["images_dir"], test_tf, BS_PER_GPU * 2,
                                 train=False, rank=rank, world=world)
    acc_test = evaluate(model, test_loader, device, rank, world)
    eval_sec = time.time() - te0
    rlog(f"test.txt evaluation ({len(job['test_samples'])} images) took {eval_sec:.1f}s")

    if main:
        result = {
            "accuracy": acc_test,
            "two_gpu_epoch_seconds_all": times,
            "ddp_loop_sec": loop_sec,
            "eval_sec": eval_sec,
            "world": world,
        }
        torch.save({k: v.detach().cpu() for k, v in core.state_dict().items()}, "/tmp/final_state.pt")
        Path(RESULT_FILE).write_text(json.dumps(result))
    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


def launch_ddp(job, world):
    if os.path.exists(RESULT_FILE):
        os.remove(RESULT_FILE)
    Path(JOB_FILE).write_text(json.dumps(job))
    if world > 1:
        mp.spawn(ddp_worker, args=(world, job), nprocs=world, join=True)
    else:
        ddp_worker(0, 1, job)
    return json.loads(Path(RESULT_FILE).read_text())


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
    log(f"CPU cores visible: {os.cpu_count()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    log("=" * 70)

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

    images_dir = str(food_root / "images")
    world = max(1, min(2, n_gpu))

    if ckpt_model is None:
        # ============================================================ FIRST RUN
        log("\n##### FIRST RUN: ImageNet-pretrained ResNet-50 on train.txt #####")
        log("Plan: epoch 1 on 1 GPU (timed) + epochs 2..15 with DDP on 2 GPUs (timed); "
            "test evaluation only once at the end.")
        job = {
            "mode": "first",
            "classes": classes,
            "images_dir": images_dir,
            "train_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in train_ids],
            "test_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in test_ids],
        }
        t_train0 = time.time()
        one_gpu_sec = run_single_gpu_epoch(job)
        res = launch_ddp(job, world)
        train_minutes = (time.time() - t_train0) / 60.0

        final_acc = res["accuracy"]
        two_times = res["two_gpu_epoch_seconds_all"]
        two_gpu_sec = float(np.mean(two_times)) if two_times else None
        state = torch.load("/tmp/final_state.pt", map_location="cpu", weights_only=False)

        log("=" * 70)
        log(f"FINAL test top-1 accuracy: {final_acc:.4f}")
        log(f"SINGLE_GPU_EPOCH_SECONDS={one_gpu_sec:.1f}")
        if two_gpu_sec:
            log(f"TWO_GPU_EPOCH_SECONDS(avg)={two_gpu_sec:.1f}")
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
            "one_gpu_epoch_sec": round(float(one_gpu_sec), 1),
            "two_gpu_epoch_sec": round(two_gpu_sec, 1) if two_gpu_sec else None,
            "two_gpu_epoch_seconds_all": [round(t, 1) for t in two_times],
            "epochs": TOTAL_FIRST_RUN_EPOCHS,
            "parallelism": "DistributedDataParallel",
        }
        save_outputs(state, classes, metrics)
        return

    # ================================================================ RETRAIN RUN
    log("\n##### RETRAIN RUN: fine-tuning saved model on new batch + 30k train.txt images #####")
    prev = {}
    if ckpt_metrics is not None:
        prev = json.load(open(ckpt_metrics))
    log("previous metrics:", json.dumps(prev))

    _, saved_classes = load_checkpoint_state(ckpt_model)
    if saved_classes:
        if list(saved_classes) != list(classes):
            log("WARNING: saved class order differs from sorted classes.txt; using saved classes")
        classes = list(saved_classes)
        cls_to_idx = {c: i for i, c in enumerate(classes)}

    batch_csv = find_batch_csv(batch_dir)
    if batch_csv is None:
        raise FileNotFoundError("retrain requested but no batch_*.csv found in the batch dataset")
    batch_rows = read_batch_csv(batch_csv)
    batch_name = batch_csv.stem
    log(f"batch file: {batch_csv.name} ({len(batch_rows)} rows) -> trained_on_batch={batch_name}")

    rng = random.Random(SEED)
    extra = rng.sample(train_ids, min(RETRAIN_EXTRA_TRAIN, len(train_ids)))
    samples, skipped = [], 0
    for iid, lab in batch_rows:
        if lab in cls_to_idx:
            samples.append([iid, cls_to_idx[lab]])
        else:
            skipped += 1
    samples += [[r, cls_to_idx[r.split("/")[0]]] for r in extra]
    log(f"retrain set: {len(batch_rows) - skipped} batch rows + {len(extra)} train.txt rows = {len(samples)}"
        + (f" (skipped {skipped} rows with unknown labels)" if skipped else ""))

    job = {
        "mode": "retrain",
        "classes": classes,
        "images_dir": images_dir,
        "ckpt_model": str(ckpt_model),
        "train_samples": samples,
        "test_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in test_ids],
    }
    t_rt0 = time.time()
    res = launch_ddp(job, world)
    rt_minutes = (time.time() - t_rt0) / 60.0
    final_acc = res["accuracy"]
    state = torch.load("/tmp/final_state.pt", map_location="cpu", weights_only=False)

    log("=" * 70)
    log(f"FINAL test top-1 accuracy after retrain: {final_acc:.4f}")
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
    })
    if metrics["train_minutes"] is None:
        metrics["train_minutes"] = round(rt_minutes, 2)
    save_outputs(state, classes, metrics)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

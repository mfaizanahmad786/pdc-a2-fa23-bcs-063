# PDC Assignment 2 - FA23-BCS-063 (MUHAMMAD FAIZAN AHMAD)

CSC334 Parallel and Distributed Computing, Fall 2026. Automated multi-GPU training and
deployment pipeline for the Food-101 image classifier.

## Pipeline
1. **Split** - `split.py` (Appendix A, unchanged) with `config/fa23-bcs-063.json` gives the personal
   stratified split: `train.txt` (70%, 70,700 images) and `test.txt` (20%, 20,200 images).
2. **Training on Kaggle (GPU T4 x2)** - `kaggle/train.py` is pushed with `kaggle kernels push` and
   reads Food-101 directly from the Kaggle dataset `dansbecker/food-101`.
   - First run (no `model.pt` in the checkpoint dataset): ImageNet-pretrained ResNet-50
     (`IMAGENET1K_V2`), 1 epoch on one GPU (timed) followed by 15 epochs with `nn.DataParallel`
     on both T4s (each timed). Writes `model.pt` and `metrics.json`.
   - Later runs (`model.pt` present): load it and fine-tune for 5 epochs on the new batch
     (`data/batch_XX.csv`) plus 30,000 random images from `train.txt`.
3. **Serving** - `app/main.py` (FastAPI) loads `model.pt` + `metrics.json` and exposes
   `GET /accuracy` and `POST /predict` (multipart, field `image`). Built with the `Dockerfile`
   (CPU PyTorch) and published to Docker Hub as `faizix/fa23-bcs-063-food101`.
4. **Jenkins (Part-II)** - a GitHub webhook on pushes to this repo starts a Freestyle job that uploads the
   new batch to the private Kaggle dataset, retrains on Kaggle, downloads the outputs, compares the new
   accuracy with the live `/accuracy`, and redeploys (`model deployed`) or keeps the old model
   (`model rejected`).

## Layout
```
config/fa23-bcs-063.json   personal config (seed, split fractions)
split.py                   official split script (Appendix A)
data/                      incoming batches (batch_XX.csv: image_id,label)
kaggle/train.py            multi-GPU training / retraining script
kaggle/kernel-metadata.json
app/                       FastAPI service
Dockerfile
README.md
```

## Endpoints
- `GET /accuracy` -> `{"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}`
- `POST /predict` (multipart, file field `image`) -> `{"label", "confidence"}`

"""PDC Assignment 2 (CSC334, Fall 2026) - FA23-BCS-063 - multi-GPU Food-101 training on Kaggle (GPU T4 x2).

  * First run  (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50.
      Epoch 1 on 1 GPU (cuda:0, timed) in this process -> /tmp/ep1_state.pt ->
      epochs 2..12 (11 epochs) with DistributedDataParallel on 2 GPUs, launched with
      torchrun as separate processes (/tmp/ddp_worker.py) -> one evaluation on test.txt ->
      /kaggle/working/model.pt and metrics.json.   (12 epochs in total)
  * Retrain run (model.pt exists): 5 DDP epochs on 2 GPUs on the new batch rows + 30,000 random
      train.txt images, one evaluation on test.txt, write model.pt and metrics.json
      (gpus and train_minutes kept from the first run).

No torch.multiprocessing spawn is used anywhere (it hangs inside Kaggle's script execution);
DataLoaders use the default Linux fork start method, and DDP workers are separate processes
started by torch.distributed.run.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import csv
import importlib.util
import json
import random
import subprocess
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
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
ROLL = "fa23-bcs-063"
STUDENT_ID = "FA23-BCS-063"
SEED = 1234

TOTAL_FIRST_RUN_EPOCHS = 12
FIRST_RUN_DDP_EPOCHS = TOTAL_FIRST_RUN_EPOCHS - 1   # epochs 2..12
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA_TRAIN = 30000
BS_1GPU = 64
WORKERS_EP1 = 4
PROGRESS_EVERY = 250

EP1_STATE = "/tmp/ep1_state.pt"
JOB_FILE = "/tmp/pdc_job.json"
RESULT_FILE = "/tmp/pdc_ddp_result.json"
FINAL_STATE = "/tmp/final_state.pt"
WORKER_FILE = "/tmp/ddp_worker.py"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

import base64 as _b64
DDP_WORKER_SRC = _b64.b64decode(
    "IiIiRERQIHdvcmtlciBmb3IgUERDIEEyIEZBMjMtQkNTLTA2MyAobGF1bmNoZWQgYnkgdHJhaW4ucHkgdmlhIHRvcmNoLmRpc3Ry"
    "aWJ1dGVkLnJ1bikuCgpVc2FnZTogcHl0aG9uIC1tIHRvcmNoLmRpc3RyaWJ1dGVkLnJ1biAtLXN0YW5kYWxvbmUgLS1ucHJvY19w"
    "ZXJfbm9kZT1OIC90bXAvZGRwX3dvcmtlci5weSBKT0JfRklMRQpSZWFkcyBSQU5LIC8gTE9DQUxfUkFOSyAvIFdPUkxEX1NJWkUg"
    "ZnJvbSB0aGUgZW52aXJvbm1lbnQgc2V0IGJ5IHRvcmNocnVuLgoiIiIKaW1wb3J0IG9zCgpvcy5lbnZpcm9uLnNldGRlZmF1bHQo"
    "Ik9NUF9OVU1fVEhSRUFEUyIsICIyIikKCmltcG9ydCBqc29uCmltcG9ydCByYW5kb20KaW1wb3J0IHN5cwppbXBvcnQgdGltZQoK"
    "aW1wb3J0IG51bXB5IGFzIG5wCmltcG9ydCB0b3JjaAppbXBvcnQgdG9yY2guZGlzdHJpYnV0ZWQgYXMgZGlzdAppbXBvcnQgdG9y"
    "Y2gubm4gYXMgbm4KZnJvbSBQSUwgaW1wb3J0IEltYWdlCmZyb20gdG9yY2gubm4ucGFyYWxsZWwgaW1wb3J0IERpc3RyaWJ1dGVk"
    "RGF0YVBhcmFsbGVsIGFzIEREUApmcm9tIHRvcmNoLnV0aWxzLmRhdGEgaW1wb3J0IERhdGFMb2FkZXIsIERhdGFzZXQsIERpc3Ry"
    "aWJ1dGVkU2FtcGxlcgpmcm9tIHRvcmNodmlzaW9uIGltcG9ydCBtb2RlbHMsIHRyYW5zZm9ybXMKClNFRUQgPSAxMjM0CkJTX1BF"
    "Ul9HUFUgPSA2NApXT1JLRVJTX1BFUl9SQU5LID0gMgpQUk9HUkVTU19FVkVSWSA9IDIwMApFUDFfU1RBVEUgPSAiL3RtcC9lcDFf"
    "c3RhdGUucHQiClJFU1VMVF9GSUxFID0gIi90bXAvcGRjX2RkcF9yZXN1bHQuanNvbiIKRklOQUxfU1RBVEUgPSAiL3RtcC9maW5h"
    "bF9zdGF0ZS5wdCIKCk1FQU4gPSBbMC40ODUsIDAuNDU2LCAwLjQwNl0KU1REID0gWzAuMjI5LCAwLjIyNCwgMC4yMjVdCgoKZGVm"
    "IGxvZygqYSk6CiAgICBwcmludCgqYSwgZmx1c2g9VHJ1ZSkKCgpjbGFzcyBGb29kRGF0YXNldChEYXRhc2V0KToKICAgIGRlZiBf"
    "X2luaXRfXyhzZWxmLCBzYW1wbGVzLCBpbWFnZXNfZGlyLCB0cmFuc2Zvcm0pOgogICAgICAgIHNlbGYuc2FtcGxlcyA9IHNhbXBs"
    "ZXMKICAgICAgICBzZWxmLmltYWdlc19kaXIgPSBzdHIoaW1hZ2VzX2RpcikKICAgICAgICBzZWxmLnRyYW5zZm9ybSA9IHRyYW5z"
    "Zm9ybQoKICAgIGRlZiBfX2xlbl9fKHNlbGYpOgogICAgICAgIHJldHVybiBsZW4oc2VsZi5zYW1wbGVzKQoKICAgIGRlZiBfX2dl"
    "dGl0ZW1fXyhzZWxmLCBpKToKICAgICAgICByZWwsIHkgPSBzZWxmLnNhbXBsZXNbaV0KICAgICAgICB3aXRoIEltYWdlLm9wZW4o"
    "b3MucGF0aC5qb2luKHNlbGYuaW1hZ2VzX2RpciwgcmVsICsgIi5qcGciKSkgYXMgaW06CiAgICAgICAgICAgIGltID0gaW0uY29u"
    "dmVydCgiUkdCIikKICAgICAgICAgICAgeCA9IHNlbGYudHJhbnNmb3JtKGltKQogICAgICAgIHJldHVybiB4LCB5CgoKdHJhaW5f"
    "dGYgPSB0cmFuc2Zvcm1zLkNvbXBvc2UoWwogICAgdHJhbnNmb3Jtcy5SYW5kb21SZXNpemVkQ3JvcCgyMjQsIHNjYWxlPSgwLjYs"
    "IDEuMCkpLAogICAgdHJhbnNmb3Jtcy5SYW5kb21Ib3Jpem9udGFsRmxpcCgpLAogICAgdHJhbnNmb3Jtcy5Ub1RlbnNvcigpLAog"
    "ICAgdHJhbnNmb3Jtcy5Ob3JtYWxpemUoTUVBTiwgU1REKSwKXSkKdGVzdF90ZiA9IHRyYW5zZm9ybXMuQ29tcG9zZShbCiAgICB0"
    "cmFuc2Zvcm1zLlJlc2l6ZSgyNTYpLAogICAgdHJhbnNmb3Jtcy5DZW50ZXJDcm9wKDIyNCksCiAgICB0cmFuc2Zvcm1zLlRvVGVu"
    "c29yKCksCiAgICB0cmFuc2Zvcm1zLk5vcm1hbGl6ZShNRUFOLCBTVEQpLApdKQoKCmRlZiBtYWtlX2xvYWRlcihzYW1wbGVzLCBp"
    "bWFnZXNfZGlyLCB0cmFuc2Zvcm0sIGJhdGNoX3NpemUsIHRyYWluLCByYW5rLCB3b3JsZCk6CiAgICBkcyA9IEZvb2REYXRhc2V0"
    "KHNhbXBsZXMsIGltYWdlc19kaXIsIHRyYW5zZm9ybSkKICAgIHNhbXBsZXIgPSBOb25lCiAgICBpZiB3b3JsZCA+IDE6CiAgICAg"
    "ICAgc2FtcGxlciA9IERpc3RyaWJ1dGVkU2FtcGxlcihkcywgbnVtX3JlcGxpY2FzPXdvcmxkLCByYW5rPXJhbmssIHNodWZmbGU9"
    "dHJhaW4sCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBkcm9wX2xhc3Q9RmFsc2UsIHNlZWQ9U0VFRCkKICAg"
    "ICMgZGVmYXVsdCBMaW51eCBzdGFydCBtZXRob2QgKGZvcmspIC0gZG8gTk9UIHN3aXRjaCB0byBzcGF3bgogICAgbG9hZGVyID0g"
    "RGF0YUxvYWRlcihkcywgYmF0Y2hfc2l6ZT1iYXRjaF9zaXplLCBzaHVmZmxlPSh0cmFpbiBhbmQgc2FtcGxlciBpcyBOb25lKSwg"
    "c2FtcGxlcj1zYW1wbGVyLAogICAgICAgICAgICAgICAgICAgICAgICBudW1fd29ya2Vycz1XT1JLRVJTX1BFUl9SQU5LLCBwaW5f"
    "bWVtb3J5PVRydWUsIGRyb3BfbGFzdD1GYWxzZSwKICAgICAgICAgICAgICAgICAgICAgICAgcGVyc2lzdGVudF93b3JrZXJzPUZh"
    "bHNlKQogICAgcmV0dXJuIGxvYWRlciwgc2FtcGxlcgoKCmRlZiBidWlsZF9tb2RlbChudW1fY2xhc3Nlcyk6CiAgICBtb2RlbCA9"
    "IG1vZGVscy5yZXNuZXQ1MCh3ZWlnaHRzPU5vbmUpCiAgICBtb2RlbC5mYyA9IG5uLkxpbmVhcihtb2RlbC5mYy5pbl9mZWF0dXJl"
    "cywgbnVtX2NsYXNzZXMpCiAgICByZXR1cm4gbW9kZWwKCgpkZWYgc3luYygpOgogICAgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFi"
    "bGUoKToKICAgICAgICB0b3JjaC5jdWRhLnN5bmNocm9uaXplKCkKCgpkZWYgdHJhaW5fb25lX2Vwb2NoKG1vZGVsLCBsb2FkZXIs"
    "IG9wdGltaXplciwgc2NhbGVyLCBjcml0ZXJpb24sIGRldmljZSwgZXBvY2hfbGFiZWwsIGlzX21haW4pOgogICAgbW9kZWwudHJh"
    "aW4oKQogICAgdG90YWwsIGxvc3Nfc3VtLCBjb3JyZWN0ID0gMCwgMC4wLCAwCiAgICB0MCA9IHRpbWUudGltZSgpCiAgICBuX2Jh"
    "dGNoZXMgPSBsZW4obG9hZGVyKQogICAgZm9yIGksICh4LCB5KSBpbiBlbnVtZXJhdGUobG9hZGVyLCAxKToKICAgICAgICB4ID0g"
    "eC50byhkZXZpY2UsIG5vbl9ibG9ja2luZz1UcnVlLCBtZW1vcnlfZm9ybWF0PXRvcmNoLmNoYW5uZWxzX2xhc3QpCiAgICAgICAg"
    "eSA9IHkudG8oZGV2aWNlLCBub25fYmxvY2tpbmc9VHJ1ZSkKICAgICAgICBvcHRpbWl6ZXIuemVyb19ncmFkKHNldF90b19ub25l"
    "PVRydWUpCiAgICAgICAgd2l0aCB0b3JjaC5hbXAuYXV0b2Nhc3QoImN1ZGEiLCBkdHlwZT10b3JjaC5mbG9hdDE2LCBlbmFibGVk"
    "PWRldmljZS50eXBlID09ICJjdWRhIik6CiAgICAgICAgICAgIG91dCA9IG1vZGVsKHgpCiAgICAgICAgICAgIGxvc3MgPSBjcml0"
    "ZXJpb24ob3V0LCB5KQogICAgICAgIHNjYWxlci5zY2FsZShsb3NzKS5iYWNrd2FyZCgpCiAgICAgICAgc2NhbGVyLnN0ZXAob3B0"
    "aW1pemVyKQogICAgICAgIHNjYWxlci51cGRhdGUoKQogICAgICAgIGJzID0geS5zaXplKDApCiAgICAgICAgdG90YWwgKz0gYnMK"
    "ICAgICAgICBsb3NzX3N1bSArPSBmbG9hdChsb3NzLmRldGFjaCgpKSAqIGJzCiAgICAgICAgY29ycmVjdCArPSBpbnQoKG91dC5k"
    "ZXRhY2goKS5hcmdtYXgoMSkgPT0geSkuc3VtKCkpCiAgICAgICAgaWYgaXNfbWFpbiBhbmQgKGkgJSBQUk9HUkVTU19FVkVSWSA9"
    "PSAwIG9yIGkgPT0gbl9iYXRjaGVzKToKICAgICAgICAgICAgZWwgPSB0aW1lLnRpbWUoKSAtIHQwCiAgICAgICAgICAgIGxvZyhm"
    "IiAgICB7ZXBvY2hfbGFiZWx9IGJhdGNoIHtpfS97bl9iYXRjaGVzfSB8IHtlbDouMGZ9cyBlbGFwc2VkIHwgIgogICAgICAgICAg"
    "ICAgICAgZiJ7dG90YWwgLyBtYXgoZWwsIDFlLTYpOi4wZn0gaW1nL3MgcGVyIEdQVSB8IGxvc3M9e2xvc3Nfc3VtIC8gbWF4KHRv"
    "dGFsLCAxKTouNGZ9IikKICAgIHJldHVybiBsb3NzX3N1bSAvIG1heCh0b3RhbCwgMSksIGNvcnJlY3QgLyBtYXgodG90YWwsIDEp"
    "CgoKQHRvcmNoLm5vX2dyYWQoKQpkZWYgZXZhbHVhdGUobW9kZWwsIGxvYWRlciwgZGV2aWNlLCB3b3JsZCk6CiAgICBtb2RlbC5l"
    "dmFsKCkKICAgIHN0YXRzID0gdG9yY2guemVyb3MoMiwgZGV2aWNlPWRldmljZSkKICAgIGZvciB4LCB5IGluIGxvYWRlcjoKICAg"
    "ICAgICB4ID0geC50byhkZXZpY2UsIG5vbl9ibG9ja2luZz1UcnVlLCBtZW1vcnlfZm9ybWF0PXRvcmNoLmNoYW5uZWxzX2xhc3Qp"
    "CiAgICAgICAgeSA9IHkudG8oZGV2aWNlLCBub25fYmxvY2tpbmc9VHJ1ZSkKICAgICAgICB3aXRoIHRvcmNoLmFtcC5hdXRvY2Fz"
    "dCgiY3VkYSIsIGR0eXBlPXRvcmNoLmZsb2F0MTYsIGVuYWJsZWQ9ZGV2aWNlLnR5cGUgPT0gImN1ZGEiKToKICAgICAgICAgICAg"
    "b3V0ID0gbW9kZWwoeCkKICAgICAgICBzdGF0c1swXSArPSAob3V0LmFyZ21heCgxKSA9PSB5KS5zdW0oKQogICAgICAgIHN0YXRz"
    "WzFdICs9IHkuc2l6ZSgwKQogICAgaWYgd29ybGQgPiAxOgogICAgICAgIGRpc3QuYWxsX3JlZHVjZShzdGF0cywgb3A9ZGlzdC5S"
    "ZWR1Y2VPcC5TVU0pCiAgICByZXR1cm4gZmxvYXQoc3RhdHNbMF0gLyBzdGF0c1sxXS5jbGFtcChtaW49MSkpCgoKZGVmIG1haW4o"
    "KToKICAgIGpvYiA9IGpzb24ubG9hZChvcGVuKHN5cy5hcmd2WzFdKSkKICAgIHJhbmsgPSBpbnQob3MuZW52aXJvbi5nZXQoIlJB"
    "TksiLCAiMCIpKQogICAgbG9jYWxfcmFuayA9IGludChvcy5lbnZpcm9uLmdldCgiTE9DQUxfUkFOSyIsICIwIikpCiAgICB3b3Js"
    "ZCA9IGludChvcy5lbnZpcm9uLmdldCgiV09STERfU0laRSIsICIxIikpCiAgICBpc19kaXN0ID0gd29ybGQgPiAxCiAgICBpZiBp"
    "c19kaXN0OgogICAgICAgIHRvcmNoLmN1ZGEuc2V0X2RldmljZShsb2NhbF9yYW5rKQogICAgICAgIGRpc3QuaW5pdF9wcm9jZXNz"
    "X2dyb3VwKCJuY2NsIikKICAgIGRldmljZSA9IHRvcmNoLmRldmljZShmImN1ZGE6e2xvY2FsX3Jhbmt9IiBpZiB0b3JjaC5jdWRh"
    "LmlzX2F2YWlsYWJsZSgpIGVsc2UgImNwdSIpCiAgICB0b3JjaC5iYWNrZW5kcy5jdWRubi5iZW5jaG1hcmsgPSBUcnVlCiAgICBy"
    "YW5kb20uc2VlZChTRUVEICsgcmFuaykKICAgIG5wLnJhbmRvbS5zZWVkKFNFRUQgKyByYW5rKQogICAgdG9yY2gubWFudWFsX3Nl"
    "ZWQoU0VFRCArIHJhbmspCiAgICBpc19tYWluID0gcmFuayA9PSAwCgogICAgZGVmIHJsb2coKmEpOgogICAgICAgIGlmIGlzX21h"
    "aW46CiAgICAgICAgICAgIGxvZygqYSkKCiAgICBybG9nKGYiW2RkcF93b3JrZXJdIHJhbmsge3Jhbmt9L3t3b3JsZH0gb24ge2Rl"
    "dmljZX0gfCAiCiAgICAgICAgIGYie3RvcmNoLmN1ZGEuZ2V0X2RldmljZV9uYW1lKGxvY2FsX3JhbmspIGlmIHRvcmNoLmN1ZGEu"
    "aXNfYXZhaWxhYmxlKCkgZWxzZSAnY3B1J30iKQoKICAgIGNsYXNzZXMgPSBqb2JbImNsYXNzZXMiXQogICAgbW9kZSA9IGpvYlsi"
    "bW9kZSJdCiAgICBtb2RlbCA9IGJ1aWxkX21vZGVsKGxlbihjbGFzc2VzKSkKCiAgICBpZiBtb2RlID09ICJmaXJzdCI6CiAgICAg"
    "ICAgZXAxID0gdG9yY2gubG9hZChFUDFfU1RBVEUsIG1hcF9sb2NhdGlvbj0iY3B1Iiwgd2VpZ2h0c19vbmx5PUZhbHNlKQogICAg"
    "ICAgIG1vZGVsLmxvYWRfc3RhdGVfZGljdChlcDFbInN0YXRlX2RpY3QiXSkKICAgIGVsc2U6CiAgICAgICAgY2twdCA9IHRvcmNo"
    "LmxvYWQoam9iWyJja3B0X21vZGVsIl0sIG1hcF9sb2NhdGlvbj0iY3B1Iiwgd2VpZ2h0c19vbmx5PUZhbHNlKQogICAgICAgIHN0"
    "YXRlID0gY2twdFsic3RhdGVfZGljdCJdIGlmIGlzaW5zdGFuY2UoY2twdCwgZGljdCkgYW5kICJzdGF0ZV9kaWN0IiBpbiBja3B0"
    "IGVsc2UgY2twdAogICAgICAgIHN0YXRlID0ge2tbbGVuKCJtb2R1bGUuIik6XSBpZiBrLnN0YXJ0c3dpdGgoIm1vZHVsZS4iKSBl"
    "bHNlIGs6IHYgZm9yIGssIHYgaW4gc3RhdGUuaXRlbXMoKX0KICAgICAgICBtb2RlbC5sb2FkX3N0YXRlX2RpY3Qoc3RhdGUpCiAg"
    "ICBtb2RlbCA9IG1vZGVsLnRvKGRldmljZSkudG8obWVtb3J5X2Zvcm1hdD10b3JjaC5jaGFubmVsc19sYXN0KQogICAgaWYgaXNf"
    "ZGlzdDoKICAgICAgICBtb2RlbCA9IEREUChtb2RlbCwgZGV2aWNlX2lkcz1bbG9jYWxfcmFua10sIG91dHB1dF9kZXZpY2U9bG9j"
    "YWxfcmFuaykKICAgIGNvcmUgPSBtb2RlbC5tb2R1bGUgaWYgaXNfZGlzdCBlbHNlIG1vZGVsCgogICAgaWYgbW9kZSA9PSAiZmly"
    "c3QiOgogICAgICAgIGNyaXRlcmlvbiA9IG5uLkNyb3NzRW50cm9weUxvc3MobGFiZWxfc21vb3RoaW5nPTAuMSkKICAgICAgICBv"
    "cHRpbWl6ZXIgPSB0b3JjaC5vcHRpbS5BZGFtVyhtb2RlbC5wYXJhbWV0ZXJzKCksIGxyPTNlLTQsIHdlaWdodF9kZWNheT0xZS00"
    "KQogICAgICAgIHRvdGFsX2Vwb2NocyA9IGludChqb2JbInRvdGFsX2Vwb2NocyJdKQogICAgICAgIHNjaGVkdWxlciA9IHRvcmNo"
    "Lm9wdGltLmxyX3NjaGVkdWxlci5Db3NpbmVBbm5lYWxpbmdMUihvcHRpbWl6ZXIsIFRfbWF4PXRvdGFsX2Vwb2NocykKICAgICAg"
    "ICBzY2FsZXIgPSB0b3JjaC5hbXAuR3JhZFNjYWxlcigiY3VkYSIsIGVuYWJsZWQ9ZGV2aWNlLnR5cGUgPT0gImN1ZGEiKQogICAg"
    "ICAgIG9wdGltaXplci5sb2FkX3N0YXRlX2RpY3QoZXAxWyJvcHRpbWl6ZXIiXSkKICAgICAgICBzY2hlZHVsZXIubG9hZF9zdGF0"
    "ZV9kaWN0KGVwMVsic2NoZWR1bGVyIl0pCiAgICAgICAgc2NhbGVyLmxvYWRfc3RhdGVfZGljdChlcDFbInNjYWxlciJdKQogICAg"
    "ICAgIGVwb2NocyA9IGludChqb2JbImRkcF9lcG9jaHMiXSkKICAgICAgICBlcG9jaF9vZmZzZXQgPSAxCiAgICBlbHNlOgogICAg"
    "ICAgIGNyaXRlcmlvbiA9IG5uLkNyb3NzRW50cm9weUxvc3MobGFiZWxfc21vb3RoaW5nPTAuMDUpCiAgICAgICAgb3B0aW1pemVy"
    "ID0gdG9yY2gub3B0aW0uQWRhbVcobW9kZWwucGFyYW1ldGVycygpLCBscj0xZS00LCB3ZWlnaHRfZGVjYXk9MWUtNCkKICAgICAg"
    "ICBlcG9jaHMgPSBpbnQoam9iLmdldCgiZGRwX2Vwb2NocyIsIDUpKQogICAgICAgIHRvdGFsX2Vwb2NocyA9IGVwb2NocwogICAg"
    "ICAgIHNjaGVkdWxlciA9IHRvcmNoLm9wdGltLmxyX3NjaGVkdWxlci5Db3NpbmVBbm5lYWxpbmdMUihvcHRpbWl6ZXIsIFRfbWF4"
    "PWVwb2NocykKICAgICAgICBzY2FsZXIgPSB0b3JjaC5hbXAuR3JhZFNjYWxlcigiY3VkYSIsIGVuYWJsZWQ9ZGV2aWNlLnR5cGUg"
    "PT0gImN1ZGEiKQogICAgICAgIGVwb2NoX29mZnNldCA9IDAKCiAgICBsb2FkZXIsIHNhbXBsZXIgPSBtYWtlX2xvYWRlcihqb2Jb"
    "InRyYWluX3NhbXBsZXMiXSwgam9iWyJpbWFnZXNfZGlyIl0sIHRyYWluX3RmLCBCU19QRVJfR1BVLAogICAgICAgICAgICAgICAg"
    "ICAgICAgICAgICAgICAgICAgVHJ1ZSwgcmFuaywgd29ybGQpCiAgICBybG9nKGYiRERQIHdvcmxkIHNpemU6IHt3b3JsZH0gfCBi"
    "YXRjaCBwZXIgR1BVOiB7QlNfUEVSX0dQVX0gKGVmZmVjdGl2ZSB7QlNfUEVSX0dQVSAqIHdvcmxkfSkgfCAiCiAgICAgICAgIGYi"
    "d29ya2VycyBwZXIgcmFuazoge1dPUktFUlNfUEVSX1JBTkt9IHwgdHJhaW4gc2FtcGxlczoge2xlbihqb2JbJ3RyYWluX3NhbXBs"
    "ZXMnXSl9IikKCiAgICB0aW1lcyA9IFtdCiAgICBmb3IgZSBpbiByYW5nZShlcG9jaHMpOgogICAgICAgIGlmIHNhbXBsZXIgaXMg"
    "bm90IE5vbmU6CiAgICAgICAgICAgIHNhbXBsZXIuc2V0X2Vwb2NoKGUpCiAgICAgICAgaWYgaXNfZGlzdDoKICAgICAgICAgICAg"
    "ZGlzdC5iYXJyaWVyKCkKICAgICAgICBzeW5jKCk7IHQwID0gdGltZS50aW1lKCkKICAgICAgICBlcCA9IGVwb2NoX29mZnNldCAr"
    "IGUgKyAxCiAgICAgICAgbG9zcywgYWNjID0gdHJhaW5fb25lX2Vwb2NoKG1vZGVsLCBsb2FkZXIsIG9wdGltaXplciwgc2NhbGVy"
    "LCBjcml0ZXJpb24sIGRldmljZSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZiJlcG9jaCB7ZXB9L3t0b3Rh"
    "bF9lcG9jaHN9IiwgaXNfbWFpbikKICAgICAgICBzeW5jKCkKICAgICAgICBpZiBpc19kaXN0OgogICAgICAgICAgICBkaXN0LmJh"
    "cnJpZXIoKQogICAgICAgIGR0ID0gdGltZS50aW1lKCkgLSB0MAogICAgICAgIHRpbWVzLmFwcGVuZChkdCkKICAgICAgICBzY2hl"
    "ZHVsZXIuc3RlcCgpCiAgICAgICAgdGFnID0gZiJbe3dvcmxkfSBHUFUgRERQXSIgaWYgbW9kZSA9PSAiZmlyc3QiIGVsc2UgZiJb"
    "e3dvcmxkfSBHUFUgRERQIHJldHJhaW5dIgogICAgICAgIHJsb2coZiJ7dGFnfSBlcG9jaCB7ZXB9L3t0b3RhbF9lcG9jaHN9IGxv"
    "c3M9e2xvc3M6LjRmfSB0cmFpbl9hY2M9e2FjYzouNGZ9ICIKICAgICAgICAgICAgIGYiZXBvY2hfdGltZT17ZHQ6LjFmfXMgVFdP"
    "X0dQVV9FUE9DSF9TRUNPTkRTPXtkdDouMWZ9IikKCiAgICB0ZTAgPSB0aW1lLnRpbWUoKQogICAgdGVzdF9sb2FkZXIsIF8gPSBt"
    "YWtlX2xvYWRlcihqb2JbInRlc3Rfc2FtcGxlcyJdLCBqb2JbImltYWdlc19kaXIiXSwgdGVzdF90ZiwgQlNfUEVSX0dQVSAqIDIs"
    "CiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIEZhbHNlLCByYW5rLCB3b3JsZCkKICAgIGFjY190ZXN0ID0gZXZhbHVh"
    "dGUobW9kZWwsIHRlc3RfbG9hZGVyLCBkZXZpY2UsIHdvcmxkKQogICAgcmxvZyhmInRlc3QudHh0IGV2YWx1YXRpb24gKHtsZW4o"
    "am9iWyd0ZXN0X3NhbXBsZXMnXSl9IGltYWdlcykgdG9vayB7dGltZS50aW1lKCkgLSB0ZTA6LjFmfXMiKQoKICAgIGlmIGlzX21h"
    "aW46CiAgICAgICAgdG9yY2guc2F2ZSh7azogdi5kZXRhY2goKS5jcHUoKSBmb3IgaywgdiBpbiBjb3JlLnN0YXRlX2RpY3QoKS5p"
    "dGVtcygpfSwgRklOQUxfU1RBVEUpCiAgICAgICAgd2l0aCBvcGVuKFJFU1VMVF9GSUxFLCAidyIpIGFzIGY6CiAgICAgICAgICAg"
    "IGpzb24uZHVtcCh7ImFjY3VyYWN5IjogYWNjX3Rlc3QsICJ0d29fZ3B1X2Vwb2NoX3NlY29uZHNfYWxsIjogdGltZXMsICJ3b3Js"
    "ZCI6IHdvcmxkfSwgZikKICAgICAgICBybG9nKGYiW2RkcF93b3JrZXJdIGRvbmUuIHRlc3QgdG9wLTEgPSB7YWNjX3Rlc3Q6LjRm"
    "fSIpCiAgICBpZiBpc19kaXN0OgogICAgICAgIGRpc3QuYmFycmllcigpCiAgICAgICAgZGlzdC5kZXN0cm95X3Byb2Nlc3NfZ3Jv"
    "dXAoKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK"
).decode()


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
    return csvs[-1] if csvs else None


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
        state, classes = ckpt["state_dict"], ckpt.get("classes")
    else:
        state, classes = ckpt, None
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    return state, classes


# ---------------------------------------------------------------- data (epoch 1, single GPU)
class FoodDataset(Dataset):
    def __init__(self, samples, images_dir, transform):
        self.samples = samples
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


def build_model(num_classes=101, pretrained=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_single_gpu_epoch(job):
    """Epoch 1 on cuda:0 in the main process (timed)."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    classes = job["classes"]
    model = build_model(len(classes), pretrained=True).to(device).to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_FIRST_RUN_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    ds = FoodDataset(job["train_samples"], job["images_dir"], train_tf)
    # default Linux fork start method, no persistent workers
    loader = DataLoader(ds, batch_size=BS_1GPU, shuffle=True, num_workers=WORKERS_EP1,
                        pin_memory=True, persistent_workers=False)
    n_batches = len(loader)
    log(f"[1 GPU ] epoch 1/{TOTAL_FIRST_RUN_EPOCHS} starting: {len(ds)} images, {n_batches} batches, "
        f"batch_size={BS_1GPU}, num_workers={WORKERS_EP1}")

    model.train()
    total, loss_sum, correct = 0, 0.0, 0
    sync(); t0 = time.time()
    for i, (x, y) in enumerate(loader, 1):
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
        loss_sum += float(loss.detach()) * bs
        correct += int((out.detach().argmax(1) == y).sum())
        if i % PROGRESS_EVERY == 0 or i == n_batches:
            el = time.time() - t0
            log(f"    epoch 1 batch {i}/{n_batches} | {el:.0f}s elapsed | {total / max(el, 1e-6):.0f} img/s | "
                f"loss={loss_sum / max(total, 1):.4f}")
    sync(); dt = time.time() - t0
    scheduler.step()
    log(f"[1 GPU ] epoch 1/{TOTAL_FIRST_RUN_EPOCHS} loss={loss_sum / max(total, 1):.4f} "
        f"train_acc={correct / max(total, 1):.4f} epoch_time={dt:.1f}s  SINGLE_GPU_EPOCH_SECONDS={dt:.1f}")
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }, EP1_STATE)
    del model, optimizer, loader, ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dt


# ---------------------------------------------------------------- DDP via torchrun
def launch_ddp(job, world):
    for f in (RESULT_FILE, FINAL_STATE):
        if os.path.exists(f):
            os.remove(f)
    Path(WORKER_FILE).write_text(DDP_WORKER_SRC)
    Path(JOB_FILE).write_text(json.dumps(job))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc_per_node={world}", WORKER_FILE, JOB_FILE]
    log("Launching DDP:", " ".join(cmd))
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    # stdout/stderr inherited so progress streams live into the Kaggle log
    subprocess.run(cmd, check=True, env=env)
    res = json.loads(Path(RESULT_FILE).read_text())
    state = torch.load(FINAL_STATE, map_location="cpu", weights_only=False)
    return res, state


def save_outputs(state, classes, metrics):
    state = {k: v.detach().cpu() for k, v in state.items()}
    torch.save({"state_dict": state, "classes": list(classes), "arch": "resnet50"}, WORK / "model.pt")
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("Saved", WORK / "model.pt", "and", WORK / "metrics.json")
    log("metrics.json =", json.dumps(metrics, indent=2))


def next_version(prev):
    try:
        return f"build-{int(str(prev).split('-')[-1]) + 1}"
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
        log(f"Plan: epoch 1 on 1 GPU (timed) + epochs 2..{TOTAL_FIRST_RUN_EPOCHS} with DDP on {world} GPUs "
            f"(timed) = {TOTAL_FIRST_RUN_EPOCHS} epochs; test evaluation only once at the end.")
        job = {
            "mode": "first",
            "classes": classes,
            "images_dir": images_dir,
            "total_epochs": TOTAL_FIRST_RUN_EPOCHS,
            "ddp_epochs": FIRST_RUN_DDP_EPOCHS,
            "train_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in train_ids],
            "test_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in test_ids],
        }
        t_train0 = time.time()
        one_gpu_sec = run_single_gpu_epoch(job)
        res, state = launch_ddp(job, world)
        train_minutes = (time.time() - t_train0) / 60.0

        final_acc = res["accuracy"]
        two_times = res["two_gpu_epoch_seconds_all"]
        two_gpu_sec = float(np.mean(two_times)) if two_times else None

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
            "parallelism": "DistributedDataParallel (torchrun)",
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
        "ddp_epochs": RETRAIN_EPOCHS,
        "train_samples": samples,
        "test_samples": [[r, cls_to_idx[r.split("/")[0]]] for r in test_ids],
    }
    t_rt0 = time.time()
    res, state = launch_ddp(job, world)
    rt_minutes = (time.time() - t_rt0) / 60.0
    final_acc = res["accuracy"]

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
    main()

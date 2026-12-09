# Harvard-Eye-FM evaluation

Test Harvard-Eye-FM against other retinal foundation models on your own fundus photographs.
One command runs linear probing and full fine-tuning for six models. Everything stays on your machine;
you send back two small files with summary metrics.

| Model | Name in the kit |
|---|---|
| Harvard-Eye-FM CLIP | `harvard-eye-fm-clip` |
| Harvard-Eye-FM DINOv3 | `harvard-eye-fm-dinov3` |
| EVA02-CLIP | `eva02-clip-orig` |
| DINOv3 | `dinov3-orig` |
| RETFound-DINOv3 | `retfound-dinov3` |
| RETFound-MAE | `retfound-mae-cfp` |

## Quick start

```
git clone https://github.com/suziccc/Harvard_FM_eval.git
cd Harvard_FM_eval
export HF_TOKEN=hf_...          # see step 2
./run.sh --csv /data/task.csv --images /data/images --weights /data/weights --out /data/output
```

Then send us `results.json` and `log.txt` from `/data/output`. The three steps below explain each part.

## Before you start

- Linux, one NVIDIA GPU, about 35 GB of free disk space.
- [Docker](https://docs.docker.com/engine/install/) with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
  or [Apptainer](https://apptainer.org/docs/admin/main/installation.html) on servers where Docker is not allowed.
  The kit picks whichever is available.

For reference, on one H100 with about 3,700 images, linear probing took a few minutes and fine-tuning all six
models about 4 hours, using up to 18 GB of GPU memory. Smaller GPUs work; the kit adapts and runs more slowly.

## Step 1. Describe your data in a CSV file

Keep your images in one folder (PNG, JPEG or TIFF; sub-folders are fine) and list them in a CSV file:

```
path,label,split,patient_id
1.jpg,0,train,P001
2.jpg,2,val,P002
sub/3.jpg,1,test,P003
```

| Column | Required | Meaning |
|---|---|---|
| `path` | yes | image file, relative to the image folder |
| `label` | yes | class of the image: a number starting at 0, or a name such as `glaucoma` |
| `split` | no | `train`, `val` or `test`, with each patient in one split. Without it the kit splits the data itself |
| `patient_id` | no | recommended; lets the kit keep each patient in one split |

One CSV file is one task. If you have several tasks, for example DR grading and glaucoma detection,
write one CSV for each and run them one after another with different `--out` folders.

## Step 2. Get access to the public models

Harvard-Eye-FM and EVA02-CLIP download without an account. RETFound and DINOv3 ask each user to accept their terms:

1. Log in to [Hugging Face](https://huggingface.co) (accounts are free).
2. On each of these pages, click "Agree and access repository":
   [RETFound-MAE](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP),
   [RETFound-DINOv3](https://huggingface.co/YukunZhou/retfound_dinov3),
   [DINOv3](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m).
3. Create a "Read" token on the [tokens page](https://huggingface.co/settings/tokens) and set it with
   `export HF_TOKEN=hf_...`. If you forget, `run.sh` asks for it.

A model you have no access to is skipped with a warning; the others still run.

## Step 3. Run

```
./run.sh --csv /data/task.csv --images /data/images --weights /data/weights --out /data/output
```

| Argument | Meaning |
|---|---|
| `--csv` | the CSV file from step 1 |
| `--images` | the image folder |
| `--weights` | where model weights are stored (created and filled on the first run, about 10 GB) |
| `--out` | where results are written |
| `--gpu 2` | optional: GPU to use, as numbered by `nvidia-smi` (default 0) |
| `--mode lp` / `--mode ft` | optional: linear probing only / fine-tuning only |
| `--models a,b` | optional: only some models, by the names in the table at the top |

The first run also downloads the container image (about 4 GB) and checks the installation.
If a run is interrupted, start the same command again; finished models are not repeated.

## What to send back

`results.json` and `log.txt` from the output folder. They contain the settings, the training curves and the
final metrics (AUROC with confidence intervals, time and GPU memory per model), and no images, file names
or per-image predictions. `results.txt` next to them is a readable summary for you.

## Weights and citation

The Harvard-Eye-FM weights are on [Hugging Face](https://huggingface.co/harrinium/Harvard-Eye-FM).
A citation will be added here.

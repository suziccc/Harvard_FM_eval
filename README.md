## Harvard-Eye-FM evaluation

Evaluate Harvard-Eye-FM and other retinal foundation models on your own fundus photographs.


### Key features

- One command runs linear probing and full fine-tuning for six models:
  Harvard-Eye-FM CLIP, Harvard-Eye-FM DINOv3, EVA02-CLIP, DINOv3, RETFound-DINOv3 and RETFound-MAE.
- Everything runs on your machine in Docker or Apptainer offline.
- You only share one small zip file with the results.


### Hardware requirements

- Linux with one NVIDIA GPU and about 20 GB of free disk space.
- Fine-tuning used up to 18 GB of GPU memory in our tests. With less memory the kit adapts automatically and runs more slowly.
- Time on one H100 for about 3,700 images: a few minutes for linear probing, about 4 hours for fine-tuning all six models.


### Data preparation

1. Put the images into one folder (png, jpeg and tiff are fine; sub-folders are fine).

The results are matched image by image, so the file names are returned together with the predictions.
Please de-identify the file names following HIPAA before running: no patient names, medical record numbers,
dates or other identifiers in file or folder names (for example `0001.jpg`, `0002.jpg`).

```
├──images
    ├──1.jpg
    ├──2.jpg
    ├──3.jpg
```

2. Write a `task.csv` file with one row per image.

```
path,label,split
1.jpg,0,train
2.jpg,2,val
3.jpg,1,test
```

- `path`: the image file, relative to the image folder.
- `label`: the class of the image, a number starting at 0 or a name such as `glaucoma`.
- `split` (optional): `train`, `val` or `test`. Keep each patient in one split. If you leave this column out, the kit splits the images at random, so please provide it when patients have several images.
- Other columns (optional): for example `age`, `sex`, `ethnicity`, `device`. They are copied into `predictions_*.csv` so that we can analyse subgroups. Please do not add names, record numbers or other identifiers.

One `task.csv` is one task. For several tasks (for example DR grading and glaucoma), write one CSV per task and run each separately.


### Install Docker

If Docker is not installed, please follow the [official instructions](https://docs.docker.com/engine/install/) and install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

On a shared server where you cannot use Docker, [Apptainer](https://apptainer.org/docs/admin/main/installation.html) also works. The kit chooses automatically.


### Model access

The Harvard-Eye-FM and EVA02-CLIP weights download automatically. RETFound and DINOv3 ask every user to accept their terms first:

1. Create a free [Hugging Face](https://huggingface.co) account and log in.
2. Open these three pages and click "Agree and access repository":
   - https://huggingface.co/YukunZhou/RETFound_mae_natureCFP
   - https://huggingface.co/YukunZhou/retfound_dinov3
   - https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m
3. Create a token of type "Read" at https://huggingface.co/settings/tokens.


### Run

1. Download this repository

```
git clone https://github.com/suziccc/Harvard_FM_eval.git
cd Harvard_FM_eval
```

2. Run it

Please substitute the paths with your own. `weights` and `output` are created if they do not exist.

```
export HF_TOKEN=hf_...     # your token from "Model access"
./run.sh --csv /data/task.csv --images /data/images --weights /data/weights --out /data/output
```

One run does everything. Before the evaluation starts, it downloads the container image (about 4 GB) and the model weights (about 10 GB); this happens only once.
If the run is interrupted, run the same command again: it skips the models that are already done.

Options:

- `--gpu 2`: use another GPU (default 0, the number shown by `nvidia-smi`).
- `--mode lp` or `--mode ft`: linear probing only or fine-tuning only.
- `--models harvard-eye-fm-clip,retfound-dinov3`: some models only. Names: `harvard-eye-fm-clip`, `harvard-eye-fm-dinov3`, `eva02-clip-orig`, `dinov3-orig`, `retfound-dinov3`, `retfound-mae-cfp`.

3. Share results

Please send us the zip file that appears in the output folder:

```
├──output
    ├──harvard_eye_fm_results_<task>_<date>.zip
```

It holds `results.json` and `log.txt` (settings, training curves, metrics, time and GPU memory per model) and
`predictions_*.csv` (one row per test image: its file name, its label and the probabilities predicted by every model).
No images are included.

Add `--task-name dr_grading` to the command to name the task in the file.


### Models

The Harvard-Eye-FM weights are at https://huggingface.co/harrinium/Harvard-Eye-FM.


### Citation

TBC

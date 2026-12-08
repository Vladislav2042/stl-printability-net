# STL Printability Classifier (PointNet)

**English** | [Русский](README.ru.md)

A neural-network check for whether a 3D model can actually be manufactured: the network takes a mesh
(an `.stl` file) and predicts **printable / non-printable** in the additive-manufacturing sense —
i.e. whether the part is a valid, manufacturable solid rather than a broken shell.

The pipeline is: `.stl` → surface point cloud (2048 points) → PointNet → binary label. A trained
checkpoint is included, so custom models can be classified immediately.

University coursework / hobby project, cleaned up for publication. Code comments are in Russian
(original), README in English.

## Why

Before a part goes to a printer or a machine shop it has to be a *closed, manifold, positive-volume*
body. Conventional checks (`mesh.is_watertight`, `mesh.is_volume`) are necessary but not sufficient —
they miss geometry that is technically closed but cannot be built (self-intersections, degenerate
faces, zero-thickness walls). This project learns those cases from examples instead of enumerating
them by hand, which is the kind of screening that saves a print or a machining run.

## Model

`src/train_pointnet.py` implements PointNet for classification:

```
input (3, 2048) → conv 64 → conv 128 → conv 1024 → global max-pool
                → fc 512 → fc 256 → fc 2
```

with batch normalisation in every block. Training: Adam, `lr = 1e-3`, batch 16, 20 epochs — sized for
a laptop/CPU run, `num_workers = 0` because of Windows.

Point sampling (`load_and_prepare`): `trimesh.sample.sample_surface(mesh, 2048)`, then centring on the
cloud mean and scaling by the maximum absolute coordinate, giving a translation- and scale-invariant
input.

## Dataset

Built from **Thingi10K**: 7 844 models in total — **5 976 printable** (`good/`) and **1 868
non-printable** (`bad/`).

The models themselves (~29 GB) are **not** versioned in this repository. Rebuild them with:

```bash
python src/get_thingi10k.py       # Thingi10K API, npz variant
python src/download_thingi.py     # direct STL download by id (small batches)
python src/classify.py            # sorts dataset/raw into dataset/good and dataset/bad
```

`src/classify.py` performs the labelling: it loads each raw mesh with Trimesh, checks watertightness,
volume and face validity, and moves the file into the matching folder.

## Layout

```
stl-printability-net/
├─ src/
│  ├─ train_pointnet.py      # PointNet definition + training loop
│  ├─ classify.py            # raw Thingi10K models -> good/bad labels
│  ├─ get_thingi10k.py       # dataset download through the Thingi10K API
│  ├─ download_thingi10k.py  # direct download by model id
│  ├─ predict_custom.py      # run the trained checkpoint on your own STLs
│  ├─ sanity_check.py        # library versions, CUDA availability, loader smoke test
│  └─ cuda_check.py          # one-liner GPU check
├─ weights/
│  └─ pointnet_printable.pth # trained checkpoint (~3 MB)
├─ test_models/              # sample STLs: mustang, navesita, var-3-10
└─ requirements.txt
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Classify your own models with the included checkpoint (run from the repository root, so that
`test_models/` and `weights/` resolve):

```bash
python src\predict_custom.py
```

Check that the environment is sane (versions, CUDA, loader):

```bash
python src\sanity_check.py
```

Retrain from scratch:

```bash
python src\get_thingi10k.py
python src\classify.py
python src\train_pointnet.py
```

## Notes and limitations

* PointNet consumes a sampled point cloud, so very thin features can be missed at 2048 points.
* Labels come from geometric heuristics applied to Thingi10K meshes, not from real print outcomes —
  the model inherits those heuristics as ground truth.
* Binary classification only; no estimate of *why* a model is unprintable (which would need a
  segmentation or a repair head).

## Stack

Python 3.10+ · PyTorch · Trimesh · Open3D · NumPy · tqdm

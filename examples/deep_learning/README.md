# Deep Learning Examples

A small PyTorch segmentation workflow, CZANN export, and ONNX Runtime
inference. These are **teaching examples**, not validated production models
or a guide to rigorous model training.

## Setup

From the workshop root, the folder containing [pixi.toml](../../pixi.toml):

```powershell
pixi install --locked
```

Open the notebooks in VS Code, select the workshop's default Pixi kernel,
and execute cells in order. The environment includes PyTorch, torchvision,
czmodel, scikit-image, and ONNX Runtime; no separate notebook `pip install`
is normally needed. GPU access is not required.

For NVIDIA GPU training, run `pixi install --locked -e napari-gpu` and select
that environment's notebook kernel instead. It includes CUDA-enabled PyTorch,
torchvision, and czmodel. Restart the kernel after changing environments;
the training notebook automatically selects CUDA when available.

On Windows, standalone scripts using this GPU environment should import
`from PIL import Image` before importing `torchvision`. This loads conda's
compatible JPEG DLL before torchvision's older bundled copy. The training
notebook already loads Pillow through matplotlib before importing torchvision.

The setup uses [workshop_utils.py](../../workshop_utils.py) to locate
`pixi.toml`, add the example directory to imports, and report paths.
For terminal commands use `pixi run --locked ...`: a VS Code interpreter
selection does not activate an existing Conda/base terminal.

## Choose a Notebook

| Notebook | Workflow | Required inputs |
| --- | --- | --- |
| [unpack_czann.ipynb](unpack_czann.ipynb) | Extract a CZANN's metadata and model into a temporary directory. | `data/DL_models/cyto2022_nuc2.czann` |
| [run_prediction_from_czann.ipynb](run_prediction_from_czann.ipynb) | Load a CZANN's ONNX model, predict one image at a time, and compare with labels. | The same CZANN plus nucleus images/labels. |
| [SingleClassSemanticSegmentation_PyTorch.ipynb](SingleClassSemanticSegmentation_PyTorch.ipynb) | Train a small three-class background/nucleus/boundary model with paired flips/quarter-turns, and export CZANN from an in-memory model or JSON specification. | Nucleus images and boundary labels; JSON specification for the optional disk-conversion section. |

Start with unpacking to inspect an existing model, then inference.
Training/export is independent: **the inference notebook defaults to
`cyto2022_nuc2.czann`, not the model produced by the training notebook**.
Changing models also requires checking input/output layout and preprocessing.

## Inputs and Outputs

- Training and inference read images from
  [data/nucleus_data/images/](../../data/nucleus_data/images/).
  Training uses the three-class
  [data/nucleus_data/labels_with_boundaries/](../../data/nucleus_data/labels_with_boundaries/);
  the separate inference notebook still uses the original binary
  [data/nucleus_data/labels/](../../data/nucleus_data/labels/).
  Training pairs PNGs by identical filenames and checks for missing masks.
  The inference notebook pairs sorted file lists; keep those lists aligned.
- Shared model inputs live in [data/DL_models/](../../data/DL_models/).
  Optional JSON conversion reads
  `model_conversion_spec_pytorch.json`; its `ModelPath` must identify the
  checkpoint saved by the notebook.
- Training saves `models/saved_torch_boundary_segmentation_model.pt` and
  `models/simple_pytorch_nuclei_boundary_segmodel.czann` relative to the
  **kernel's working directory**. To use this
  folder's [models/](models/), run with this folder as the working directory.
  JSON conversion writes `simple_nuclei_boundary_segmodel_from_json_pytorch.czann`
  to `data/DL_models`. The earlier two-class output filenames are left separate.
- Unpacking uses a temporary directory: extracted files are removed when its
  context exits. The created inference session can still be used afterward.

## Important Caveats

- Training uses random crops, horizontal/vertical flips, and rotations in
  90-degree steps. Each random choice is shared by the image and its mask,
  so alignment and narrow gaps are preserved without interpolation.
  Preview samples use fixed center crops with `augment=False`. They are
  still training images, not a held-out validation set.
- Training uses 512-pixel crops; inference preprocessing/layout must match
  the chosen model. Do not assume every CZANN has the same channel order,
  patch size, intensity range, or output classes.
- The compact U-Net has two downsampling levels, 8/16/32 feature channels,
  and skip connections that combine coarse context with fine image details.
  Labels stay at full resolution; the decoder restores the input image size.
  Training uses 300 epochs, batch size 2, and cross-entropy
  weights `[1, 1, 30]` for background, nucleus, and boundary. Boundary pixels
  are only about 0.055% of the supplied masks; ordinary unweighted training
  can ignore them. Excessive weighting can instead create thick/false
  boundaries or fragment nuclei, so inspect class precision/recall and
  object separation, not only loss. A weight of 100 produced overly thick
  boundaries in a trial; these settings are dataset-specific.
- Recreate the model and optimizer after architecture/loss changes. A fixed
  PyTorch seed helps repeat comparisons, but different devices and software
  versions may still produce different results.
- Export metadata uses channels-last shapes; PyTorch tensors use
  channels-first shapes. `Scaling` describes physical pixel sizes in meters,
  not intensity normalization. Replace the tutorial's placeholder values
  before using the exported model with calibrated microscopy data.
- The JSON-export example temporarily allowlists the notebook's own
  `SampleModel` while retaining PyTorch's `weights_only=True` loading.
  Only load trusted checkpoints; do not disable safe loading to accept
  arbitrary files.
- If imports terminate the kernel with an OpenMP conflict, use the matching
  manifest/lockfile, run `pixi install --locked`, and restart the kernel.
  The workshop selects OpenBLAS for NumPy/SciPy. Do not enable
  `KMP_DUPLICATE_LIB_OK`.
- Review save paths before rerunning training/export; checkpoints and
  generated models are outputs, not replacements for the original inputs.

## Boundary Labels

[boundary_labels.py](boundary_labels.py) creates separate three-class PNG masks
in [data/nucleus_data/labels_with_boundaries/](../../data/nucleus_data/labels_with_boundaries/).
The folder contains all three classes, not just boundaries:

| Class | Stored PNG value | Training ID |
| --- | ---: | ---: |
| Background | 0 | 0 |
| Nucleus | 128 | 1 |
| Narrow gap between nuclei | 255 | 2 |

The original binary masks are not modified. The current dataset contains
14 image/mask pairs; numbering skips `0007` and `0010`.

To generate labels from the workshop root:

```powershell
pixi run --locked python examples\deep_learning\boundary_labels.py --max-gap-pixels 2
```

Existing outputs are never overwritten; use `--output-dir` with a new directory
to try another gap width. Nuclei are identified as 8-connected components.
A background pixel is marked when its Euclidean distances to the two closest
distinct nuclei sum to at most `max_gap_pixels + 1`, measured between pixel
centers. This includes straight gaps of one or two pixels at the default setting.
Nucleus pixels, isolated outer edges, and gaps within a single connected
component are not relabeled. Already-connected nuclei cannot be separated
reliably from these binary annotations alone.

The PNGs display as black background, gray nuclei, and white boundaries in
ordinary image viewers. The generator computes IDs 0/1/2 internally and maps
them to 0/128/255 only when saving. The training dataset validates the stored
values and explicitly maps them back to IDs 0/1/2 before augmentation and
one-hot encoding. Neither encoding step changes any class's pixel locations.

Do not normalize masks or apply `ToTensor` scaling: dividing by 255 produces
intensities, not training IDs. Using `mask > 0` would merge nuclei and boundaries.
Inspect `np.unique(mask, return_counts=True)` to check stored values. The
notebook displays decoded classes with a categorical colormap and legend.
Color previews are for review only, not training targets.
For nucleus-only predictions, use `prediction == 1`; `prediction > 0` includes
the boundary class and can reconnect adjacent nuclei.

# Unsupervised Autoencoder vs. Supervised U-Net for Defect Detection

This project compares two PyTorch approaches for defect analysis:

- an **unsupervised convolutional autoencoder** trained on normal images, using reconstruction loss/error to identify anomalies;
- a **supervised U-Net** trained on images paired with defect masks.

The autoencoder is designed to learn the appearance of normal samples and expose abnormal regions through reconstruction error. The U-Net learns pixel-level defect boundaries directly from annotated masks. LabelMe-style JSON annotations can be converted to masks for supervised training.

## Method comparison

| Approach | Learning setup | Output | Primary use |
| --- | --- | --- | --- |
| Convolutional autoencoder | Unsupervised; trained on normal/good images | Reconstruction, pixel anomaly map, top-K pixel reconstruction-error score, and optional feature-level anomaly score | Detect deviations from normal appearance without defect masks |
| U-Net | Supervised; trained on images and corresponding masks | Predicted binary defect mask | Localize defects using annotated ground-truth masks |

The experiments compare these approaches conceptually and as deployed pipelines: the autoencoder relies on reconstruction loss and learned normal-image behavior, while the U-Net relies on labeled examples and directly optimizes segmentation output.

In `inference.py`, the autoencoder anomaly pipeline:

1. reconstructs the input;
2. calculates absolute reconstruction error;
3. applies a background mask and spatial smoothing;
4. reports the mean error of the top 1% pixels;
5. optionally compares encoder features for the input and reconstruction.

The U-Net is trained with a BCE + Dice loss combination and produces a pixel-level mask. The scripts do not implement a shared quantitative benchmark or fixed anomaly threshold, so they should be used consistently on the same test set when comparing model behavior.

## Project contents

| File | Purpose |
| --- | --- |
| `model.py` | Trains a convolutional autoencoder on good/normal images and saves `autoencoder.pth`. |
| `inference.py` | Loads `autoencoder.pth`, reconstructs an input image, and displays an anomaly map and overlay with reconstruction-error scores. |
| `train_segmentation.py` | Trains a supervised U-Net on paired images and masks and saves `segmentation_model.pth`. |
| `seg_inference.py` | Loads `segmentation_model.pth` and displays a predicted defect mask and overlay. |
| `json_to_mask.py` | Converts LabelMe JSON polygons labeled `scratch` into PNG masks. |
| `ok_mask.py` | Creates empty masks for a folder of normal images. |

Pre-trained experiment checkpoints are included as `autoencoder.pth` and `segmentation_model.pth`.

## Requirements

- Python 3.9 or newer
- PyTorch
- torchvision
- Pillow
- matplotlib
- NumPy
- OpenCV (`cv2`)

Install the Python dependencies with:

```bash
python -m pip install torch torchvision pillow matplotlib numpy opencv-python
```

For CUDA support, install a PyTorch build appropriate for your CUDA/driver environment.

## Data layout

Several scripts use Windows paths that are specific to the original development machine. Before running them, update the `DATA_DIR`, `MASK_DIR`, and `INPUT_DIR` constants near the top of the relevant scripts.

### Autoencoder

The autoencoder is the unsupervised reconstruction-loss approach. It is trained only on normal/good images; defect masks are not required.

`model.py` expects a folder containing normal images:

```text
<normal_images>/
  image1.bmp
  image2.png
  ...
```

Set `DATA_DIR` in `model.py`, then run:

```bash
python model.py
```

This trains for 50 epochs by default and writes `autoencoder.pth`.

Run anomaly inference with:

```bash
python inference.py path/to/image.bmp
```

The script uses `autoencoder.pth` from the current working directory and displays the original image, reconstruction, anomaly map, and overlay. It also prints top-K reconstruction-error and feature-anomaly scores.

### Segmentation

The U-Net is the supervised mask-based approach and requires paired image/mask annotations.

`train_segmentation.py` expects an image folder and a `masks` subfolder:

```text
<dataset>/
  image1.bmp
  image2.bmp
  masks/
    image1.png
    image2.png
```

Set `DATA_DIR` in `train_segmentation.py` and ensure mask filenames correspond to the input images. Train with:

```bash
python train_segmentation.py
```

Run segmentation inference with:

```bash
python seg_inference.py path/to/image.bmp
```

The script uses `segmentation_model.pth` from the current working directory.

## Creating masks

To generate scratch masks from LabelMe JSON annotations, place the JSON files and source images in the same folder, set `INPUT_DIR` in `json_to_mask.py`, and run:

```bash
python json_to_mask.py
```

Masks are written to an `masks` subfolder. Only polygons labeled `scratch` are included.

To create empty masks for normal images, update `OK_DIR` and optionally `MASK_DIR` in `ok_mask.py`, then run:

```bash
python ok_mask.py
```

## Notes

- Training and inference scripts automatically use CUDA when PyTorch detects a CUDA device; otherwise they use CPU.
- Image size, batch size, epoch count, learning rate, and other settings are defined in the scripts.
- Paths in the scripts are currently machine-specific; update them for your environment.
- The scripts use Matplotlib and will display plots/windows interactively. Run them in an environment that supports GUI output, or modify the plotting sections for headless use.
- The autoencoder and U-Net have different supervision requirements and output types; reconstruction-loss scores and U-Net mask probabilities are not directly interchangeable. If reporting a quantitative comparison, evaluate both on the same test set and record the thresholding rule and relevant metrics.

# Deep Learning Training Pipeline

This directory contains the training scripts to train the U-Net model for Lunar Crater segmentation.

## Prerequisites

Ensure you have installed the required ML libraries:
```bash
pip install tensorflow numpy opencv-python
```

## Dataset Structure

For the script to work, you must structure your dataset exactly like this:
```text
training/
└── data/
    ├── images/
    │   ├── img1.png
    │   ├── img2.png
    │   └── ...
    └── masks/
        ├── img1.png
        ├── img2.png
        └── ...
```
> **Note:** The filenames in `images/` and `masks/` must match exactly. The masks should be binary images (black background, white craters).

## How to Run

### 1. Dry-Run (Testing the pipeline)
If you just want to verify that the code compiles, the model builds, and the training loop executes without crashing, run the mock command:
```bash
python train.py --mock --epochs 3
```
This will generate 20 fake black images with white circles, train the network on them, and output a test `.h5` file.

### 2. Actual Training
Once your dataset is placed in `data/images` and `data/masks`, run:
```bash
python train.py --epochs 30 --batch_size 16
```

## Outputs
The script uses a `ModelCheckpoint` callback. Once training completes (or triggers Early Stopping), the best weights are automatically saved to:
`../backend/app/ml/weights/crater_unet.h5`

The backend API is already configured to automatically load this `.h5` file if it exists!

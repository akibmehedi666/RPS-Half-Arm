# Rock Paper Scissors Webcam

Real-time Rock, Paper, Scissors (and "None") gesture recognition running directly in the web browser from a webcam feed using deep learning.

The project consists of two core components:
1. **Model Training Pipeline (`model_training/`)**: A transfer learning pipeline built with TensorFlow/Keras using MobileNetV2, supporting local custom image datasets as well as TensorFlow Datasets (`tfds`).
2. **Web Deployment Application (`RPS_webcam_js/`)**: A lightweight Flask web application that serves a client-side inference interface where OpenCV.js captures and mirrors video frames, and TensorFlow.js executes model predictions in real time entirely inside the user's browser.

---

## Table of Contents
- [Overview](#overview)
- [Design Note: Why Not DVS or Binary Masking?](#design-note-why-not-dvs-or-binary-masking)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Model & AI Pipeline](#model--ai-pipeline)
- [Dataset Organization](#dataset-organization)
- [Training Instructions](#training-instructions)
- [Deployment & Running Locally](#deployment--running-locally)
- [Webcam Runtime Prediction Pipeline](#webcam-runtime-prediction-pipeline)
- [Configuration Reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Technical Limitations](#technical-limitations)

---

## Overview

Traditional gesture recognition often requires streaming video frames to a remote server for prediction, introducing network latency and privacy concerns. This project eliminates both issues by performing **100% client-side inference** in the browser:

- The user presents a hand gesture (**Rock**, **Paper**, **Scissors**, or **None**) in front of their webcam.
- OpenCV.js flips the video feed (for a natural mirror effect) and extracts a designated bounding region.
- TensorFlow.js runs the quantized/converted MobileNetV2 classifier in the browser runtime.
- Predictions update dynamically on screen at a throttled rate (5 Hz) to maintain high frame rates without overloading the client CPU.
- No video or images are sent to any remote server or stored anywhere.

---

## Design Note: Why Not DVS (Event-Camera) Conversion or Binary Masking?

This project uses standard RGB video frames processed directly by a MobileNetV2-based classifier for speed. Alternatives like **v2e** (DVS/event-camera simulation) and binary background masking were considered but not used, because they add processing overhead that conflicts with this project's real-time, in-browser goal:

- **v2e is far too slow for live use.** It runs roughly 50–200× slower than real-time, even on a GPU, since it is built for offline dataset generation, not live inference. That is incompatible with a real-time webcam-to-prediction pipeline.
- **Binary masking adds an extra processing step** for no real gain here — it slows down each frame without improving classification accuracy for this task.

Instead, this project keeps the pipeline lightweight: raw RGB frames pass straight into a MobileNetV2-based model, deployed via TensorFlow.js for fast, real-time, client-side inference in the browser.

---

## Technology Stack

The project relies on the following technologies, each fulfilling a specific role:

| Technology | Role in Project | Implementation Details |
| :--- | :--- | :--- |
| **Python (3.8)** | Training & Server Runtime | Executes dataset preprocessing, model training, and the local Flask HTTP server. |
| **TensorFlow / Keras (2.2.0)** | Model Architecture & Training | Defines the MobileNetV2 transfer learning model, data generators (`ImageDataGenerator`), optimizers (`Nadam`), and exports models as SavedModel. |
| **MobileNetV2** | Pretrained Feature Extractor | Serves as the lightweight convolutional backbone, initialized with pre-trained ImageNet weights (`include_top=False`, input shape `224×224×3`). |
| **TensorFlow Datasets (`tfds`)** | Online Dataset Loader | Optional data source in `train_model.py` for downloading the official `rock_paper_scissors` dataset. |
| **TensorFlow Lite (`TFLite`)** | Model Export & Quantization | Export utility (`tf.lite.TFLiteConverter`) used to create `.tflite` models optimized for mobile/embedded latency and size. |
| **TensorFlow.js (`tfjs 1.0.0`)** | Client-Side In-Browser Inference | Executes the model directly on the client browser (`tf.loadLayersModel`, `tf.browser.fromPixels`, `tf.image.resizeBilinear`, `model.predict`). |
| **Flask (1.1.2)** | Web Server & Asset Routing | Serves static HTML/CSS/JS assets, video feed iframe, and serves `model.json` + binary weight shards (`/models/<filename>`). |
| **OpenCV.js (3.4)** | In-Browser Image Manipulation | Mirrors webcam feed horizontally (`cv.flip`), crops Region of Interest (ROI) bounding box, and renders onto HTML5 canvas (`cv.imshow`). |
| **HTML5 & CSS** | User Interface | Provides responsive layout, target bounding box overlay (`#pred_box`), canvas rendering targets, and classification overlays (`#pred_text`). |

---

## Project Architecture

```text
Rock-Paper-Scissors-Webcam/
├── README.md                           # Project documentation
├── requirements.txt                    # Root environment requirements
├── misc/
│   └── example_screenshots.png         # Demo screenshots
│
├── model_training/                     # Model training & conversion pipeline
│   ├── train_model.py                  # Main training script (Keras MobileNetV2)
│   ├── requirements.txt                # Training dependencies (TensorFlow 2.2, Pillow, etc.)
│   ├── file_manager.py                 # Dataset balancing, splitting, and directory copy utility
│   ├── datasets/                       # Dataset directories
│   │   ├── donbonjenbi_RPS_dataset2/   # Reference dataset with train/val/test splits
│   │   ├── my_dataset/                 # Flat raw image dataset (rock, paper, scissors, none)
│   │   └── my_dataset_split/           # Structured dataset (train/, val/, test/ splits)
│   ├── models/                         # Saved training artifacts
│   │   ├── RockPaperScissors_model/    # TensorFlow SavedModel exports (e.g. 0001/saved_model.pb)
│   │   └── RockPaperScissors_model_TFLite/ # TFLite model exports (.tflite)
│   └── utils/                          # Standalone helper scripts
│       ├── convert_images_in_dir.py    # Offline image augmentation/chroma masking
│       ├── convert_to_TFLite.py        # SavedModel to TFLite conversion & quantization
│       ├── convert_to_TFjs.py          # Keras to TensorFlow.js conversion script
│       └── file_manager.py             # Duplicate copy of dataset file manager
│
└── RPS_webcam_js/                      # Web application deployment
    ├── main.py                         # Flask entrypoint (runs server on 127.0.0.1:8080)
    ├── requirements.txt                # Flask deployment dependencies
    ├── app.yaml                        # Google App Engine deployment configuration
    └── RPS_webcam/                     # Flask application package
        ├── __init__.py                 # Flask app factory and MODEL_FOLDER config
        ├── routes.py                   # HTTP route handlers (/, /video_feed, /models/<filename>)
        ├── templates/
        │   ├── index.html              # Main page wrapper with iframe
        │   └── video_feed.html         # Camera canvas and model inference view
        └── static/
            ├── style.css               # UI layout and bounding box styles
            ├── script.js               # Client camera logic, OpenCV.js & TF.js inference
            ├── opencv.js               # Pre-compiled OpenCV JavaScript library
            ├── favicon.ico             # Browser favicon
            ├── models/                 # Active TensorFlow.js model (model.json + weight shards)
            └── models_test/            # Alternative/backup model directory
```

---

## Model & AI Pipeline

The pipeline uses a two-phase transfer learning approach on MobileNetV2 followed by conversion for web delivery:

```text
[ Dataset: Image Folders or TFDS ]
                 │
                 ▼
[ Preprocessing: Resize to 224x224, Scale to [-1, 1], Data Augmentations ]
                 │
                 ▼
[ MobileNetV2 Backbone (ImageNet Pretrained, 224x224x3) ]
                 │
                 ▼
[ GlobalAveragePooling2D Layer ]
                 │
                 ▼
[ Dense Softmax Output Layer (num_classes: 4) ]
                 │
                 ▼
[ Phase 1: Train Head Only (Base Frozen, Nadam LR=1e-4) ]
                 │
                 ▼
[ Phase 2: Fine-Tuning (Base Unfrozen, Nadam LR=5e-6, Early Stopping) ]
                 │
                 ▼
[ Model Export: SavedModel + TFLite ]
                 │
                 ▼
[ TensorFlow.js Web Model (model.json + binary shards) ]
                 │
                 ▼
[ In-Browser Real-Time Inference (OpenCV.js + TF.js) ]
```

### Architecture Details
- **Base Model**: `keras.applications.mobilenet_v2.MobileNetV2` (ImageNet pre-trained weights, top classification layers excluded).
- **Pooling**: `keras.layers.GlobalAveragePooling2D()` reduces 7×7 feature maps to a 1280-dimensional feature vector.
- **Classification Head**: `keras.layers.Dense(4, activation='softmax')` outputs probability distributions across four classes: `rock`, `paper`, `scissors`, and `none`.
- **Loss Function**: `sparse_categorical_crossentropy` (integer-encoded labels).
- **Optimizer**: `keras.optimizers.Nadam` with decay parameters $\beta_1 = 0.9, \beta_2 = 0.999$.

### Two-Phase Training
1. **Phase 1 (Frozen Backbone)**: All layers in MobileNetV2 are set to `trainable = False`. Only the dense classification head is trained using `LR_FIRST_ROUND = 0.0001`.
2. **Phase 2 (End-to-End Fine-Tuning)**: The backbone layers are unfrozen (`trainable = True`) and fine-tuned using a reduced learning rate `LR_SECOND_ROUND = 0.000005`. An `EarlyStopping` callback monitors validation error (`patience = 6`, `restore_best_weights = True`).

---

## Dataset Organization

The training script supports two dataset modes via `DATA_SOURCE`:

### 1. `local_folder` Mode
When using `DATA_SOURCE = 'local_folder'`, `train_model.py` uses `ImageDataGenerator.flow_from_directory()`. **It strictly expects `train/`, `val/`, and `test/` subfolders** inside `LOCAL_DATASET_DIR`:

```text
datasets/my_dataset_split/
├── train/
│   ├── rock/
│   ├── paper/
│   ├── scissors/
│   └── none/
├── val/
│   ├── rock/
│   ├── paper/
│   ├── scissors/
│   └── none/
└── test/
    ├── rock/
    ├── paper/
    ├── scissors/
    └── none/
```

*Note: If your raw dataset is structured as flat class folders (`datasets/my_dataset/{rock,paper,scissors,none}`), split the dataset into `train/`, `val/`, and `test/` partitions before training.*

### 2. `tfds` Mode
When `DATA_SOURCE = 'tfds'`, `train_model.py` automatically downloads the standard `rock_paper_scissors` dataset using `tensorflow_datasets`. It splits the dataset into:
- Test: standard TFDS test split
- Validation: first 16% of training data (`train[:16%]`)
- Training: remaining 84% of training data (`train[16%:]`)

---

## Training Instructions

### 1. Set Up Environment
Due to TensorFlow 2.2.0 compatibility requirements, use **Python 3.8**:

```bash
# From the repository root:
python3.8 -m venv model_training/.venv
source model_training/.venv/bin/activate

# Upgrade pip and install pinned training dependencies:
pip install -r model_training/requirements.txt
pip install "protobuf==3.20.3" "tensorflow-metadata==0.24.0" pillow
```

### 2. Configure Training Variables
Open `model_training/train_model.py` and configure the settings near the top:

```python
DATA_SOURCE = 'local_folder'                  # 'local_folder' or 'tfds'
LOCAL_DATASET_DIR = 'datasets/my_dataset_split'
CLASS_NAMES = ['rock', 'paper', 'scissors', 'none']
REFRESH_DATASET = False                       # True only when pulling from Google Drive in Colab
EPOCHS_FIRST_ROUND = 10                       # Initial training epochs (frozen backbone)
EPOCHS_SECOND_ROUND = 200                     # Fine-tuning epochs (unfrozen backbone)
```

### 3. Run Training
Run the training script from inside `model_training/`:

```bash
cd model_training
export MPLBACKEND=Agg   # Headless matplotlib backend for non-GUI environments
python3 train_model.py
```

### 4. Output Artifacts
Once training finishes, the model is automatically saved to:
- **TensorFlow SavedModel**: `model_training/models/RockPaperScissors_model/<version>/` (`saved_model.pb` + variables)
- **TFLite Model**: `model_training/models/RockPaperScissors_model_TFLite/<version>/converted_model.tflite`

---

## Deployment & Running Locally

The web application runs using Flask and serves the client-side TensorFlow.js model to the browser.

### 1. Set Up Deployment Environment

```bash
# From repository root:
cd RPS_webcam_js
python3.8 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the Server
Launch the Flask development server:

```bash
python3 main.py
```

Console output will indicate the server is active:
```text
 * Serving Flask app "RPS_webcam" (lazy loading)
 * Running on http://127.0.0.1:8080/ (Press CTRL+C to quit)
```

### 3. Access in Browser
Open your browser to:
```text
http://127.0.0.1:8080/
```
Grant camera permissions when prompted. The web application will initialize OpenCV.js, download `model.json` and its binary weight shards from `/models/model.json`, and start live predictions.

---

## Webcam Runtime Prediction Pipeline

The client-side inference loop executes entirely within the browser (`RPS_webcam_js/RPS_webcam/static/script.js`):

```text
 Webcam Feed (navigator.mediaDevices.getUserMedia)
                         │
                         ▼
        Hidden <video> Element (640×480)
                         │
                         ▼ (30 FPS loop)
         Offscreen Buffer Canvas (640×480)
                         │
                         ▼
           OpenCV.js Processing:
           1. cv.flip(img, 1) [Horizontal mirror]
           2. cv.imshow('canvas') [Render to visible screen]
                         │
                         ▼ (Throttled to 5 Hz / PRED_RATE)
           Crop ROI Box: cv.Rect(0, 0, 350, 350)
                         │
                         ▼
            Hidden Secondary Canvas (canvas2)
                         │
                         ▼
        TensorFlow.js Preprocessing:
        1. tf.browser.fromPixels(canvas2)
        2. tf.image.resizeBilinear(crop, [224, 224])
        3. Normalization: (pixel / 127.5) - 1.0
        4. Reshape to [1, 224, 224, 3]
                         │
                         ▼
              model.predict(tensor)
                         │
                         ▼
          Softmax Probabilities [p0, p1, p2, p3]
                         │
                         ▼
          argMax -> Predicted Class (Rock/Paper/Scissors/None)
                         │
                         ▼
     Update UI: Text Label (#pred_text) & Bounding Box
```

---

## Configuration Reference

Key variables in `model_training/train_model.py`:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `DATA_SOURCE` | `str` | `'local_folder'` | Source of training data: `'local_folder'` or `'tfds'`. |
| `LOCAL_DATASET_DIR`| `str` | `'datasets/my_dataset_split'` | Relative path to local dataset containing `train/`, `val/`, `test/`. |
| `CLASS_NAMES` | `list` | `['rock','paper','scissors','none']` | Subdirectory names to load from each dataset split. |
| `REFRESH_DATASET` | `bool` | `False` | When `True` in Colab, copies dataset from Google Drive to local storage. |
| `LR_FIRST_ROUND` | `float` | `0.0001` | Learning rate for Phase 1 (frozen base model). |
| `EPOCHS_FIRST_ROUND`| `int` | `1` | Number of epochs for Phase 1 training. |
| `LR_SECOND_ROUND` | `float` | `0.000005` | Learning rate for Phase 2 (fine-tuning unfrozen base model). |
| `EPOCHS_SECOND_ROUND`| `int` | `1` | Maximum epochs for Phase 2 fine-tuning. |
| `EARLY_STOPPING_PATIENCE`| `int` | `6` | Epochs without validation improvement before early stopping triggers. |
| `MODEL_NAME` | `str` | `'RockPaperScissors_model'` | Base name used when saving model directories. |
| `MODEL_VERSION` | `int` | `1` | Integer version formatted as 4 digits (`0001`) in save paths. |

Key runtime constants in `RPS_webcam_js/RPS_webcam/static/script.js`:

| Constant | Default | Description |
| :--- | :--- | :--- |
| `FPS` | `30` | Target display frame rate for webcam rendering via OpenCV.js. |
| `PRED_RATE` | `5` | Prediction frequency in Hz (evaluates 5 times per second to minimize CPU load). |
| `width`, `height`| `640`, `480` | Internal canvas stream dimensions. |
| `p1`, `p2` | `(0,0)`, `(350,350)` | Coordinates defining the hand capture Region of Interest (ROI). |

---

## Troubleshooting

### 1. `ImportError: Could not import PIL.Image`
- **Cause**: Keras `ImageDataGenerator.flow_from_directory()` relies on Pillow to decode image files from disk.
- **Fix**: Install Pillow in your virtual environment: `pip install pillow`.

### 2. Protobuf `TypeError: Descriptors cannot be created directly`
- **Cause**: TensorFlow 2.2.0 was built with Protobuf 3.x. Modern Protobuf (v4/v5) breaks generated descriptor checks.
- **Fix**: Pin protobuf to a compatible release: `pip install "protobuf==3.20.3"`.

### 3. Matplotlib `AttributeError: module '_tkinter' has no attribute '__file__'`
- **Cause**: Headless environments lack a Tkinter GUI display.
- **Fix**: Set headless backend before running Python: `export MPLBACKEND=Agg`.

### 4. `AttributeError: module 'tensorflow_metadata...schema_pb2' has no attribute 'STRUCT'`
- **Cause**: Version mismatch between `tensorflow-datasets` and `tensorflow-metadata`.
- **Fix**: Install `tensorflow-metadata==0.24.0`.

### 5. Browser Webcam Not Starting (`getUserMedia` Error)
- **Cause**: Modern browsers require HTTPS or `localhost`/`127.0.0.1` to grant camera permissions.
- **Fix**: Ensure you access the app via `http://localhost:8080/` or `http://127.0.0.1:8080/` rather than an external IP, and ensure camera permissions are allowed in browser settings.

---

## Technical Limitations

Based on the current implementation, the following design characteristics and limitations apply:

1. **Fixed Hand Region of Interest (ROI)**:
   The inference pipeline does not use an object detector or hand tracking (such as MediaPipe). Instead, it crops a fixed 350×350 region in the top-left portion of the mirrored feed (`cv.Rect(0, 0, 350, 350)`). Users must place their hand inside the dashed bounding box on screen.
2. **Dataset Directory Structure Requirement**:
   `train_model.py` assumes a multi-split structure (`train/`, `val/`, `test/`). Pointing `LOCAL_DATASET_DIR` directly at a flat folder of class directories will raise a `FileNotFoundError`.
3. **Legacy Dependency Constraints**:
   The training pipeline is configured for TensorFlow 2.2.0, which requires Python ≤ 3.8. Attempting to install the root `requirements.txt` on Python 3.9+ will fail due to missing binary wheels.
4. **Prediction Throttling**:
   To prevent high CPU usage and browser lag on lower-end devices, model prediction is capped at 5 Hz (`PRED_RATE = 5`) while the video display updates at 30 FPS.
5. **Single-Hand Detection**:
   The classification head maps input solely to one of four mutually exclusive classes (`rock`, `paper`, `scissors`, or `none`) via softmax. It is designed for single-hand input.

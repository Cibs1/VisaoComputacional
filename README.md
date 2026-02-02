# Computer Vision Project 

## architecture
[ Webcam Frame ]
       ↓
[ MediaPipe Hand Detection ]
       ↓
[ Compute Hand Bounding Box ]
       ↓
[ Crop Hand ]
       ↓
[ Resize 224×224 ]
       ↓
[ Normalize (ImageNet) ]
       ↓
[ CNN Classifier (PyTorch) ]
       ↓
[ Predicted Gesture Label ]

## Readme

# VisaoComputacional
Trabalho de Visao Computacional

# architecture
[ Webcam Frame ]
       ↓
[ MediaPipe Hand Detection ]
       ↓
[ Compute Hand Bounding Box ]
       ↓
[ Crop Hand ]
       ↓
[ Resize 224×224 ]
       ↓
[ Normalize (ImageNet) ]
       ↓
[ CNN Classifier (PyTorch) ]
       ↓
[ Predicted Gesture Label ]

1. Requirements
Operating System

Windows 10/11 (recommended, OS features fully supported)

macOS (window control limited but functional)

Linux (cursor + basic window ops)

Hardware

GPU strongly recommended (NVIDIA w/ CUDA)

Webcam

Python

Python 3.10

All dependencies installed via requirements.txt

2. Install Dependencies

Create the virtual environment:

python -m venv venv


Activate it:

Windows

venv\Scripts\activate


macOS/Linux

source venv/bin/activate


Install requirements:

pip install -r requirements.txt


If using Windows and window-management features:

pip install pywin32

3. Dataset Setup (HaGRID lightweight version)
Link for downloading the dataset (lightweight version):
https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip

Place the HaGRID dataset inside:

data/hagrid/


Expected folder structure:

data/hagrid/<gesture_name>/<image_files>


Example:

data/hagrid/palm/*.jpg
data/hagrid/fist/*.jpg
data/hagrid/stop/*.jpg
...

3.2. (optional)
fill data/backgrounds with images of your own background to increase model adaptability to your background

4. Preprocessing the Dataset

This step:

Collects all images

Runs quality filtering

Performs class balancing

Creates stratified, leakage-free train/val/test splits

Generates class names

Outputs preprocessing reports

Run:

python preprocessing/preprocess_hagrid.py


This produces:

preprocessing/reports/
 ├── class_balance_report.json
 ├── dataset_report.json
 ├── quality_filtered_images.json
 ├── train_split.json
 ├── val_split.json
 ├── test_split.json
 └── class_names.json

5. Training the Model

The training script uses:

EfficientNet-B2

Partial freezing (early blocks frozen, later blocks trainable)

Heavy but realistic augmentations

Validation metrics every epoch

Checkpoint saving

A full set of final test reports

Start training:

python training/train.py


Outputs will appear in:

training/checkpoints/
training/reports/
training/logs/   (TensorBoard)

View TensorBoard:
tensorboard --logdir training/logs


Final reports include:

Confusion matrix

ROC curves

PR curves

Calibration curves

F1/balanced accuracy/AUC evolution

Misclassified image grid

Classification report PDF

6. Running Real-Time Gesture Control

Connect a webcam and run:

python inference/real_time_test.py --checkpoint training/checkpoints/best_model.pth

Supported OS gestures:
Gesture	Action
one	Move cursor
point	Click
fist → palm	Maximize window
palm → fist	Restore window
grip	Drag window
mute (hold 1s)	Mute
two_up + mute	Unmute
stop → stop_inverted	ALT-TAB cycling
little_finger	Minimize window
take_picture	Screenshot
xsign (hold 1s)	Close active window
🧩 7. Project Structure
project/
│
├── preprocessing/
│   ├── preprocess_hagrid.py
│   ├── dataset_builder.py
│   ├── dataset_inspection.py
│   ├── transform_config.py
│   └── reports/
│
├── training/
│   ├── train.py
│   ├── eval_utils.py
│   ├── history_utils.py
│   ├── checkpoints/
│   └── reports/
│
├── inference/
│   ├── real_time_test.py
│   └── gesture_mapping.py
│
├── controller/
│   └── os_control.py
│
├── tracking/
│   └── hand_tracker_thread.py
│
└── requirements.txt

8. Reproducing Results

To fully reproduce the model:

Run preprocessing

Train the model

Load checkpoint

Run inference

All splits, class names, augmentations, training configs, and checkpoints are deterministic.

##IMPORTANT

If the you have no good GPU go to mediapipe_training and use that architecture to train your model, read mediapipe_training/QUICKSTART.md and mediapipe_training/README.md

# Program working

You can see our presentation in this link to see the model working:
https://drive.google.com/file/d/162CU87Rbj6b0Iq4u2pUbt5ERLVjf3sLa/view?usp=sharing

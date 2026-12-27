# 🌿 GreenLeaf AI

**Plant Disease Detection Using Deep Learning**

Upload a leaf photo or take a camera snapshot to compare the model's three highest-scoring labels. GreenLeaf AI recognizes 38 healthy and diseased leaf categories across 14 crops. The Streamlit app includes a trained TensorFlow/Keras model, so you can try it without the training dataset.

[Run locally](#run-locally) · [Validation results](#validation-results) · [Training notebook](./Plant_Disease_Detection_7_Layer%20-nb.ipynb)

![GreenLeaf AI application demonstration](./GifDemo.gif)

## Validation results

The [saved notebook](./Plant_Disease_Detection_7_Layer%20-nb.ipynb) reports **92.28% validation accuracy** on 1,140 images. Training used 4,560 images from a PlantVillage subset. Each of the 38 classes contributed 30 validation images.

| Metric | Validation score |
| --- | ---: |
| Accuracy | 92.28% |
| Macro precision | 92.81% |
| Macro recall | 92.28% |
| Macro F1 | 92.27% |

Performance varied across classes. For example, the model identified 23 of 30 grape black rot images correctly (76.67% recall). The same validation split guided checkpoint selection. Independent field performance remains unmeasured.

**Interpreting a prediction.** The model always chooses from the 38 known categories, even for an unrelated photo. Its softmax scores rank alternatives. The scores are uncalibrated, so a high score alone cannot confirm a plant disease. Lighting, backgrounds and unfamiliar symptoms can change the result.

## Run locally

Use Python 3.11. In Windows PowerShell, run the commands below from the folder where you want to clone the repository. If you already have a copy, open `Mini Project` and start at the virtual environment command.

```powershell
git clone https://github.com/Darshan200601M/AI23531-DEEP-LEARNING.git
Set-Location "AI23531-DEEP-LEARNING\Mini Project"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_model.py
.\.venv\Scripts\python.exe -m streamlit run stream.py
```

On macOS or Linux, open `Mini Project` and run the following commands with a compatible Python 3.11 installation.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check_model.py
.venv/bin/python -m streamlit run stream.py
```

Open the local URL printed by Streamlit. Choose **Upload leaf image** for a JPG or PNG, or **Camera snapshot** to capture a single frame. The camera option requires browser permission.

The smoke test checks the bundled model's input and output shapes, RGB conversion and score normalization on synthetic images. To inspect classification quality, see the notebook's classification report and confusion matrix.

### Optional desktop interface

For the desktop app, use a Python installation with Tk support. On Windows, install the extra dependencies and start the app from the same folder. Press **Q** in the camera window to stop capture.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe Application.py
```

## Project files

| File | What it does |
| --- | --- |
| [stream.py](./stream.py) | Streamlit interface for uploads and camera snapshots |
| [Application.py](./Application.py) | Optional Tk desktop interface with OpenCV webcam capture |
| [leaf_model.py](./leaf_model.py) | Shared model path, class labels and image preprocessing with Pillow and NumPy |
| [check_model.py](./check_model.py) | Offline check of the saved model and its predictions |
| [Training notebook](./Plant_Disease_Detection_7_Layer%20-nb.ipynb) | Training run, evaluation metrics and error analysis |

## How the model works

1. Both interfaces use [leaf_model.py](./leaf_model.py) to convert images to RGB, resize them to 224 × 224 and scale pixel values to 0–1.
2. Seven convolutional layers extract features using batch normalization and ReLU. Max pooling reduces spatial dimensions, and dropout regularizes training.
3. Global average pooling and a dense layer feed a 38-way softmax classifier. [Streamlit](./stream.py) displays the three highest scores.

## Training and evaluation

Open the [notebook](./Plant_Disease_Detection_7_Layer%20-nb.ipynb) in Google Colab. Supply your own PlantVillage subset, update the Drive archive path and verify the extracted class folders match `DATA_DIR`. The dataset is separate from this repository. The [Colab script export](./plant_disease_detection_7_layer.py) also contains notebook shell commands.

The notebook includes data augmentation, validation curves, a confusion matrix, Grad-CAM examples and a TensorFlow Lite export. If you retrain, check the new class indices against `LABELS` in `leaf_model.py` before replacing [the saved model](./plant_disease_cnn7_best.keras).

**Dataset background** · Mohanty, Hughes and Salathé (2016), [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419).

Developed for AI23531 Deep Learning at Rajalakshmi Engineering College.

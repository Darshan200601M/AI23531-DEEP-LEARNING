# GreenLeaf AI

**Plant leaf classification with a seven-convolution CNN and Streamlit**

Upload a leaf photo or take a camera snapshot to compare the model's three highest-scoring labels. GreenLeaf AI recognizes 38 healthy and diseased leaf categories across 14 crops. The trained Keras model is included, so you can try the app without downloading the training dataset.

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

**Interpreting a prediction.** The model always chooses from the 38 known categories, even for an unrelated photo. Its softmax scores rank alternatives. A high score alone cannot confirm a plant disease. Lighting, backgrounds and unfamiliar symptoms can change the result.

## Run locally

Use Python 3.11. Start in a parent folder in Windows PowerShell. If you already have the project, open the Mini Project folder and start at the virtual environment command.

```powershell
git clone https://github.com/Darshan200601M/AI23531-DEEP-LEARNING.git
Set-Location "AI23531-DEEP-LEARNING\Mini Project"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_model.py
.\.venv\Scripts\python.exe -m streamlit run stream.py
```

On macOS or Linux, open the project folder and run the following commands with a compatible Python 3.11 installation.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check_model.py
.venv/bin/python -m streamlit run stream.py
```

Open the local URL printed by Streamlit. Choose **Upload leaf image** for a JPG or PNG, or **Camera snapshot** to capture a single frame. The camera option requires browser permission.

The smoke test checks the bundled model's input and output shapes, RGB conversion and score normalization on synthetic images. To inspect classification quality, see the notebook's classification report and confusion matrix.

### Optional desktop interface

For a Tk desktop with a webcam, install the extra dependencies in the same environment and run the desktop app. Press **Q** in the camera window to stop capture.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe Application.py
```

## How the model works

1. Both interfaces use [leaf_model.py](./leaf_model.py) to convert images to RGB, resize them to 224 × 224 and scale pixel values to 0–1.
2. Seven convolutional layers extract features. Pooling reduces spatial dimensions, and dropout regularizes training.
3. Global average pooling and a dense layer feed a 38-way softmax classifier. [Streamlit](./stream.py) displays the three highest scores.

## Training and evaluation

Open the [notebook](./Plant_Disease_Detection_7_Layer%20-nb.ipynb) in Google Colab. Supply your own PlantVillage subset, update the Drive archive path and verify the extracted class folders match `DATA_DIR`. The dataset is separate from this repository. The [Colab script export](./plant_disease_detection_7_layer.py) also contains notebook shell commands.

The notebook includes data augmentation, validation curves, a confusion matrix, Grad-CAM examples and a TensorFlow Lite export. If you retrain, check the new class indices against `LABELS` in `leaf_model.py` before replacing [the saved model](./plant_disease_cnn7_best.keras).

**Dataset background** · Mohanty, Hughes and Salathé (2016), [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419).

Developed for AI23531 Deep Learning at Rajalakshmi Engineering College.

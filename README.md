# Brain Tumor MRI Classification

A deep-learning project that classifies brain MRI scans into four classes: **glioma, meningioma, pituitary tumor and no tumor**. I trained and compared five models in a Kaggle notebook, then built a Streamlit app that loads the MobileNetV2 model and classifies an uploaded image.

**Live demo:** [brain-tumor-mri-classification-eet9njtaenis2sl4pguuux.streamlit.app](https://brain-tumor-mri-classification-eet9njtaenis2sl4pguuux.streamlit.app/) (runs on Streamlit Community Cloud; the first load can take a minute while the app wakes up).

> **Learning project only.** This app is for education and research. It is not a medical device and must not be used for diagnosis.

## Results

Test accuracy on the 1,311 images of the dataset's `Testing` folder, from my training notebook:

| Model | Approach | Test accuracy |
| --- | --- | --- |
| MobileNetV2 | transfer learning + fine-tuning of the last 20 layers | **92.1%** |
| DenseNet121 | transfer learning + fine-tuning of the last 30 layers | 89.9% |
| CNN baseline | 3 convolution blocks trained from scratch | 86.1% |
| ResNet50 | frozen base, trained for 1 epoch only | 67.1% |
| EfficientNetB0 | frozen base | 41.3% |

- **MobileNetV2 was chosen** for the app: it had the best accuracy and is small and fast enough for a web app on a CPU.
- ResNet50 was trained for only one epoch, so its result is not a fair comparison.
- EfficientNetB0 did not learn (validation accuracy stayed around 28-36%). A likely cause is that the images were scaled to 0-1, while the Keras EfficientNet models expect pixel values of 0-255.

**Note on the model file:** `models/MobileNetV2_CLEAN.keras` is the MobileNetV2 checkpoint saved **before** the fine-tuning step. The 92.1% above was measured on the fine-tuned model, which is not in this repository, so the app's model can be somewhat less accurate.

## Data

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle. The data is not included in this repository.

| Split | Images |
| --- | --- |
| Training (80% of the Training folder) | 4,569 |
| Validation (20%, stratified) | 1,143 |
| Test (Testing folder) | 1,311 |

Images were resized to 224 x 224 and scaled to 0-1. Training used augmentation (rotation, zoom, shifts, shear, horizontal flip, brightness) and class weights.

## How it works

1. `predict.py` loads the model once, resizes the image to 224 x 224 RGB and scales it to 0-1, exactly as in training.
2. The model returns one probability per class. The class order is alphabetical, as Keras sorted the training folders: glioma, meningioma, no tumor, pituitary.
3. `app.py` shows the predicted class, its confidence and the probability of every class.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest -q             # 4 tests: class order, preprocessing, model file, model output
streamlit run app.py  # then open http://localhost:8501
```

It runs on a CPU; no GPU is needed.

## Project structure

```
├── app.py                         # Streamlit app
├── predict.py                     # model loading, preprocessing and prediction
├── models/MobileNetV2_CLEAN.keras # trained MobileNetV2 (before fine-tuning)
├── tests/test_predict.py
└── requirements.txt
```

## Tools

Python, TensorFlow / Keras, MobileNetV2, DenseNet121, ResNet50, EfficientNetB0, scikit-learn, Streamlit, pytest.

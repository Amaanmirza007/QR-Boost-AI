# QR-Boost AI

Intelligent QR Code Recognition Using Machine Learning and Adaptive Image Processing

Application of Artificial Intelligence (CSET312), Bennett University. A still-image QR recognition prototype using a supervised Decision Tree to select a classical enhancement only after standard OpenCV decoding fails.

## Run locally

From the extracted repository directory, using Python (the original experiments used Python 3.15 on Windows):

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501, upload a PNG/JPG/JPEG/WEBP image and click Scan QR Code. Tkinter is needed by the scanner module; use a Python installation with Tk support. The supplied pickle is from the original experiment; load only trusted model files. If scikit-learn versions differ, retrain with `python train_model.py` before launching.

## Reproduce experiments

Run commands from the repository root. The supplied dataset and model are already present; regeneration overwrites the generated files.

```powershell
python generate_test.py
python generate_dataset.py
python evaluate.py
python generate_ai_dataset.py
python label_dataset.py
python train_model.py
python benchmark.py
```

The preliminary dataset uses `test_qr.png` with payload `QR Boost AI Test`. The AI dataset contains 720 synthetic images from 60 distinct payloads; 48 payloads (576 images) are training and 12 (144 images) are held out. The model is fitted only to baseline failures (317 training and 73 test samples). Labels are the first successful enhancement in the configured order or `Unrecoverable`; all successful methods are retained in the CSV. Five features: brightness, contrast, Laplacian variance, median residual and entropy. The model uses max_depth=6, min_samples_leaf=3, class_weight=balanced, random_state=42.

## Recorded results

| Method | Correct / 144 | Accuracy | Mean latency (ms) |
|---|---:|---:|---:|
| Baseline | 71 | 49.31% | 14.28 |
| Fixed Median | 87 | 60.42% | 21.93 |
| Rule Based | 91 | 63.19% | 22.65 |
| AI Assisted | 91 | 63.19% | 18.64 |
| Exhaustive | 92 | 63.89% | 47.05 |

Classifier accuracy: 88.64% training, 83.56% held-out baseline failures; macro F1 0.65, weighted F1 0.84. AI adds 20 correct decodes (+13.89 percentage points). Timing is one recorded local run, not a guaranteed speedup. On five phone photographs of one QR payload, baseline and AI-assisted pipeline each decoded four; no extra real-photo recovery was demonstrated. Distant image failed. Model confidence is not a calibrated probability of successful QR decoding.

## Repository contents

- `app.py`, `ai_scanner.py`: Streamlit UI and inference.
- `preprocessing.py`, `features.py`: image transformations and feature extraction.
- `generate_ai_dataset.py`, `label_dataset.py`, `train_model.py`: training pipeline.
- `benchmark.py`, `evaluate.py`: evaluation.
- `scanner.py`, `enhanced_scanner.py`, `generate_test.py`, `generate_dataset.py`: preliminary experiments.
- `ai_dataset/`, `dataset/`, `training_data.csv`, `qr_model.pkl`: data and trained model.
- `real_world/`: five original phone photographs (review before public upload).

## Limitations

Synthetic, mostly QR-centric training images; imbalanced labels; a single selected enhancement may fail; no demonstrated real-photo gain in the small sample. Future work: QR localization, multiscale crops, diverse real-image training and repeated randomized timing tests.

## References

- Breiman et al., Classification and Regression Trees (1984).
- Zuiderveld, Contrast Limited Adaptive Histogram Equalization (1994).
- Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12 (2011), 2825–2830.
- OpenCV QRCodeDetector: https://docs.opencv.org/4.x/de/dc3/classcv_1_1QRCodeDetector.html
- Streamlit documentation: https://docs.streamlit.io/

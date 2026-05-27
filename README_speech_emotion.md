# 🎙️ Speech Emotion Recognition (SER)

> Classifying human emotions from audio recordings using acoustic feature extraction and XGBoost.

---

## 📌 Overview

This project analyzes `.wav` audio files to detect 8 emotions from speech using the **RAVDESS** dataset format. It extracts audio features (MFCCs, Chroma, Spectral Contrast), trains an XGBoost classifier, and includes rich interactive visualizations with Plotly.

---

## 🎭 Emotion Classes

| Code | Emotion |
|------|---------|
| 1 | Neutral |
| 2 | Calm |
| 3 | Happy |
| 4 | Sad |
| 5 | Angry |
| 6 | Fear |
| 7 | Disgust |
| 8 | Surprise |

Emotion labels are parsed directly from the **RAVDESS filename convention** (e.g., `03-01-05-01-01-01-01.wav` → Angry).

---

## 🔄 Pipeline

```
WAV Files  →  Feature Extraction  →  CSV Export  →  Cleaning  →  EDA
    →  Encoding + Scaling  →  Train/Test Split  →  XGBoost  →  Evaluation  →  Save Model
```

---

## 🎵 Audio Feature Extraction

For each `.wav` file, 3 feature types are extracted using **librosa**:

| Feature | Dimension | Description |
|---|---|---|
| **MFCCs** | 13 | Mel-Frequency Cepstral Coefficients — vocal tract shape |
| **Chroma** | 12 | Pitch class distribution across 12 semitones |
| **Spectral Contrast** | 7 | Difference between peaks and valleys in spectrum |

**Total features per sample: 32** (13 + 12 + 7)

```python
features = np.hstack([mfccs, chroma, contrast])
```

---

## 🧹 Data Cleaning

- Null value check
- Duplicate detection and removal
- **Outlier removal** using IQR method across all numeric feature columns

---

## 📊 EDA & Visualizations

The project uses both **Matplotlib/Seaborn** and **Plotly** for interactive exploration:

| Plot | Type | Library |
|---|---|---|
| Emotion distribution bar chart | Interactive | Plotly |
| Emotion proportion donut chart | Interactive | Plotly |
| Feature boxplot (outlier detection) | Static | Seaborn |
| Swarm plot (feature_1 per emotion) | Static | Seaborn |
| Correlation matrix heatmap | Static | Seaborn |
| 3D scatter plot (feature_1/2/3) | Interactive 3D | Plotly |
| Radar chart (mean features per emotion) | Interactive | Plotly |
| Heartbeat wave animation | Animated | Plotly |

### 🌊 Heartbeat Wave Animation
An animated visualization showing simulated heartbeat-like waveforms for 4 mood types (Happy, Sad, Angry, Calm) with interactive buttons to switch between moods.

---

## ⚙️ Preprocessing

- **LabelEncoder** for emotion string labels → saved as `label_encoder.pkl`
- **StandardScaler** for feature normalization → saved as `scaler.pkl`
- **Train/Test split:** 80% / 20%, `random_state=42`

---

## 🤖 Model

**XGBoost Classifier**

```python
XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    eval_metric='mlogloss'
)
```

- Evaluation metric: **Accuracy**
- Labels inverse-transformed back to emotion strings for final reporting

---

## 💾 Saved Artifacts

| File | Description |
|---|---|
| `features.csv` | Extracted audio features dataset |
| `model.pkl` | Trained XGBoost emotion classifier |
| `scaler.pkl` | StandardScaler for feature normalization |
| `label_encoder.pkl` | LabelEncoder for emotion labels |

---

## 🔮 Inference Example

```python
import joblib
import numpy as np
import librosa

# Load saved artifacts
model   = joblib.load("model.pkl")
scaler  = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

def predict_emotion(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfccs   = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).T, axis=0)
    stft    = np.abs(librosa.stft(y))
    chroma  = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sr).T, axis=0)
    
    features = np.hstack([mfccs, chroma, contrast]).reshape(1, -1)
    features_scaled = scaler.transform(features)
    
    pred_encoded = model.predict(features_scaled)
    return encoder.inverse_transform(pred_encoded)[0]

print(predict_emotion("path/to/audio.wav"))
```

---

## 📦 Requirements

```
numpy
pandas
librosa
tqdm
matplotlib
seaborn
plotly
scikit-learn
xgboost
joblib
```

Install with:
```bash
pip install numpy pandas librosa tqdm matplotlib seaborn plotly scikit-learn xgboost joblib
```

---

## 📁 Dataset Structure

The project expects RAVDESS-format `.wav` files organized by actor:

```
data/
├── Actor_01/
│   ├── 03-01-01-01-01-01-01.wav
│   └── ...
├── Actor_02/
│   └── ...
└── ...
```

---

## 📁 Project Structure

```
speech_emotion_recognition/
├── data/
│   └── Actor_XX/  (RAVDESS .wav files)
├── features.csv
├── model.pkl
├── scaler.pkl
├── label_encoder.pkl
└── test_final.ipynb
```

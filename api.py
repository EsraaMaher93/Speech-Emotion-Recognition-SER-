import joblib
from flask import Flask, request, jsonify
import numpy as np
import librosa
import os

app = Flask(__name__)

# تحميل الـ Scaler والـ Model والـ Encoder
scaler = joblib.load("scaler.pkl")
model = joblib.load(r"E:\final_project\model.pkl")
encoder = joblib.load("label_encoder.pkl")

print("Expected features from scaler:", scaler.n_features_in_)  # لازم يطلع 32

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    # MFCCs - 13
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).T, axis=0)
    print("MFCC shape:", mfccs.shape)

    # Chroma - 12
    stft = np.abs(librosa.stft(y))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    print("Chroma shape:", chroma.shape)

    # Spectral Contrast - 7
    contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sr).T, axis=0)
    print("Contrast shape:", contrast.shape)

    # دمجهم
    features = np.hstack([mfccs, chroma, contrast])
    print("Final features shape:", features.shape)

    return features


# ===== API Endpoint للتنبؤ =====
@app.route('/predict', methods=['POST'])
def predict():
    print(">>> predict function reached!")  # تأكيد دخول الدالة

    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    
    audio_file = request.files['audio']
    file_path = "temp_audio.wav"
    audio_file.save(file_path)

    try:
        # استخراج الـ features
        features = extract_features(file_path)
        print("DEBUG - Features shape right before scaling:", features.shape)

        # عمل scaling للـ features
        features_scaled = scaler.transform([features])

        # التنبؤ
        prediction = model.predict(features_scaled)
        predicted_label = encoder.inverse_transform(prediction)[0]

        # حذف الملف بعد ما نخلص
        if os.path.exists(file_path):
            os.remove(file_path)

        return jsonify({"prediction": predicted_label})

    except Exception as e:
        print("ERROR:", str(e))  # يظهر الخطأ في التيرمنال
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)

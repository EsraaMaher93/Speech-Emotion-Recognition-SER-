import streamlit as st
import requests
import os

# عنوان الـ API (غيري الـ port لو مختلف)
API_URL = "http://127.0.0.1:5000/predict"

# عنوان التطبيق
st.title("🎵 Audio Emotion Recognition")
st.write("ارفع ملف صوتي وسيتم التنبؤ بالمشاعر 🐣")

# رفع ملف صوتي
uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3"])

if uploaded_file is not None:
    # عرض اسم الملف
    st.write(f"📂 File selected: {uploaded_file.name}")

    # زرار لإرسال الملف للـ API
    if st.button("🔍 Predict Emotion"):
        try:
            # تجهيز الملف للإرسال
            files = {"audio": uploaded_file.getvalue()}

            # إرسال الملف للـ API
            response = requests.post(API_URL, files={"audio": (uploaded_file.name, uploaded_file.getvalue())})

            # قراءة الرد من الـ API
            if response.status_code == 200:
                result = response.json()
                st.success(f"🎭 Predicted Emotion: **{result['prediction']}**")
            else:
                st.error(f"❌ Error: {response.json().get('error', 'Unknown error occurred')}")

        except Exception as e:
            st.error(f"⚠️ An error occurred: {str(e)}")

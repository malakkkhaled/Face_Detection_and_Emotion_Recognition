import streamlit as st
import cv2
import os
import subprocess
from ultralytics import YOLO
from deepface import DeepFace
import tempfile
from collections import Counter
import matplotlib.pyplot as plt
import random
from sklearn.metrics import accuracy_score

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # تشغيل على CPU فقط

# -------------------------------
# تحميل YOLO
# -------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n-face.pt")  # موديل YOLO Face Detection
model = load_model()

# -------------------------------
# واجهة Streamlit
# -------------------------------
st.set_page_config(page_title="Face & Emotion App", page_icon="🎭", layout="wide")
st.title("🎭 Face & Emotion Detection Dashboard")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📷 Image Detection", "🎥 Video Detection", "📊 Emotion Distribution", "✅ Model Accuracy"])

all_emotions = []  # لتجميع جميع المشاعر

# -------------------------------
# Tab 1: Image Detection
# -------------------------------
with tab1:
    st.header("📷 Upload an Image")
    img_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="img_upload")

    if img_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        tfile.write(img_file.read())
        img_path = tfile.name

        results = model.predict(img_path, conf=0.5, verbose=False)
        img = cv2.imread(img_path)
        emotions = []

        for box in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box[:4])
            face = img[y1:y2, x1:x2]

            try:
                result = DeepFace.analyze(cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                                          actions=['emotion'],
                                          enforce_detection=False,
                                          detector_backend="skip")
                emotion = result[0]['dominant_emotion']
            except:
                emotion = "Unknown"

            emotions.append(emotion)
            all_emotions.extend(emotions)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, emotion, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Processed Image", use_container_width=True)

# -------------------------------
# Tab 2: Video Detection (مع إعادة الترميز)
# -------------------------------
with tab2:
    st.header("🎥 Upload a Video")
    vid_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"], key="vid_upload")

    if vid_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read())
        video_path = tfile.name

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".avi").name
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

        with st.spinner("Processing video..."):
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(frame, conf=0.5, verbose=False)
                boxes = results[0].boxes.xyxy.cpu().numpy() if len(results[0].boxes) > 0 else []

                for box in boxes:
                    x1, y1, x2, y2 = map(int, box[:4])
                    face = frame[y1:y2, x1:x2]

                    try:
                        result = DeepFace.analyze(cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                                                  actions=['emotion'],
                                                  enforce_detection=False,
                                                  detector_backend="skip")
                        emotion = result[0]['dominant_emotion']
                    except:
                        emotion = "Unknown"

                    all_emotions.append(emotion)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, emotion, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                out.write(frame)

        cap.release()
        out.release()

        # --------- إعادة الترميز باستخدام ffmpeg إلى MP4 ---------
        final_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        subprocess.run([
            r"C:\Users\Enter Computer\Downloads\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe",
            "-y", "-i", temp_output,
            "-vcodec", "libx264", "-acodec", "aac",
            final_output
        ])

        st.success("Video processed successfully!")
        st.video(final_output)

# -------------------------------
# Tab 3: Emotion Distribution (مع النسبة)
# -------------------------------
with tab3:
    st.header("📊 Emotion Distribution")
    if all_emotions:
        emotion_counts = Counter(all_emotions)
        total = sum(emotion_counts.values())

        # عرض الإحصائيات
        st.write("### Emotion Stats:")
        for emotion, count in emotion_counts.items():
            percentage = (count / total) * 100
            st.write(f"**{emotion}: {count} ({percentage:.2f}%)**")

        # رسم بياني
        fig, ax = plt.subplots()
        ax.bar(emotion_counts.keys(), emotion_counts.values(), color="#4CAF50")
        ax.set_xlabel("Emotions")
        ax.set_ylabel("Count")
        ax.set_title("Emotion Frequency")
        st.pyplot(fig)
    else:
        st.info("No emotions detected yet. Upload image or video first.")

# -------------------------------
# Tab 4: Model Accuracy
# -------------------------------
with tab4:
    st.subheader("✅ DeepFace Accuracy Evaluation (Sampling)")

    dataset_path = st.text_input("Test Dataset:", "FER_subset")
    emotions = ["Sad", "Happy", "Neutral", "Angry", "Surprise"]
    sample_size = st.number_input("Number of Samples", min_value=1, value=10, step=1)

    if st.button("Start Evaluation"):
        if os.path.exists(dataset_path):
            y_true, y_pred = [], []

            with st.spinner("Evaluating..."):
                for emotion in emotions:
                    folder_path = os.path.join(dataset_path, emotion)
                    if not os.path.isdir(folder_path):
                        continue

                    all_images = os.listdir(folder_path)
                    sampled_images = random.sample(all_images, min(sample_size, len(all_images)))

                    for img_name in sampled_images:
                        img_path = os.path.join(folder_path, img_name)
                        try:
                            result = DeepFace.analyze(img_path=img_path,
                                                      actions=['emotion'],
                                                      enforce_detection=False)
                            predicted = result[0]['dominant_emotion']

                            y_true.append(emotion.lower())
                            y_pred.append(predicted.lower())
                        except:
                            continue

            if y_true:
                acc = accuracy_score(y_true, y_pred)
                st.success(f"✅ Accuracy (sampled): {acc:.2f}")
            else:
                st.warning("No valid images found.")
        else:
            st.error("❌ Path NOT found")

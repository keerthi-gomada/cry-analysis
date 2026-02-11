import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

# Load trained model
model = tf.keras.models.load_model("babycry_cnn.h5")

# Define your class names (IMPORTANT: use same order as training)
classes = ["belly_pain", "burping", "discomfort", "hungry", "tired"]  # CHANGE according to your dataset

def create_spectrogram(audio_file, image_file="temp.png"):
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    y, sr = librosa.load(audio_file, sr=None)
    ms = librosa.feature.melspectrogram(y=y, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)

    librosa.display.specshow(log_ms, sr=sr)

    plt.axis('off')
    fig.savefig(image_file, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

# Test audio file
audio_path = "test.wav"   # replace with your test file

# Create spectrogram
create_spectrogram(audio_path)

# Load spectrogram image
img = image.load_img("temp.png", target_size=(224, 224))
img_array = image.img_to_array(img)

# Normalize
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
prediction = model.predict(img_array)

predicted_class = classes[np.argmax(prediction)]
confidence = np.max(prediction)

print("Predicted Class:", predicted_class)
print("Confidence:", confidence)

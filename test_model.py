from tensorflow.keras.models import load_model

print("Loading emotion model...")
model = load_model("emotion_model.h5", compile=False)
print("✅ Model loaded successfully")

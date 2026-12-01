
import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import os

IMG_SIZE = 128
MODEL_PATH = "pneumonia_cnn.keras"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Make sure it is in the Colab working directory."
    )

model = tf.keras.models.load_model(MODEL_PATH)

def predict_image(image):
    if image is None:
        return {"Normal": 0, "Pneumonia": 0}, "Please upload an X-ray image."

    image = image.convert("L").resize((IMG_SIZE, IMG_SIZE))
    image_array = np.asarray(image, dtype="float32")
    image_array = image_array.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

    probability = float(model.predict(image_array, verbose=0)[0][0])

    scores = {
        "Normal": 1 - probability,
        "Pneumonia": probability
    }

    prediction = "Pneumonia" if probability >= 0.35 else "Normal"

    return scores, f"Prediction: {prediction}"

demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload Chest X-ray"),
    outputs=[
        gr.Label(num_top_classes=2, label="Classification Scores"),
        gr.Textbox(label="Prediction")
    ],
    title="AI Pneumonia Classification System",
    description=(
        "A chest X-ray classification application powered by a customized CNN. "
        "Academic research only — not clinically validated and not for medical diagnosis."
    )
)

if __name__ == "__main__":
    demo.launch(share=True)

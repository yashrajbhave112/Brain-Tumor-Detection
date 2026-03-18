from flask import Flask, render_template, request
import numpy as np
import os
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="tumor_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']


def predict_tumor(image_path):
    img = Image.open(image_path).resize((128, 128))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0).astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_details[0]['index'])
    idx = np.argmax(prediction)
    confidence = float(np.max(prediction))

    if class_labels[idx] == "notumor":
        return "NO TUMOR", confidence
    else:
        return f"TUMOR: {class_labels[idx]}", confidence


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    image_path = None
    confidence_text = None

    if request.method == "POST":
        file = request.files.get("file")

        if file and file.filename != "":
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            result, confidence = predict_tumor(path)
            image_path = path
            confidence_text = f"{confidence * 100:.2f}%"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence_text,
        image_path=image_path
    )



if __name__ == "__main__":
    app.run(debug=True)

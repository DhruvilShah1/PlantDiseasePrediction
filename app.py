from flask import Flask, render_template, request , jsonify
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)

model = tf.keras.models.load_model("cnn_model.keras")
class_names = ["Healthy", "Powdery", "Rust"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None

    if request.method == "POST":
        file = request.files["image"]

        img = Image.open(file).convert("RGB").resize((224, 224))
        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img)
        class_id = np.argmax(preds)
        confidence = round(float(np.max(preds)) * 100, 2)
        prediction = class_names[class_id]
        
        return jsonify({"prediction": prediction, "confidence": confidence})


    return render_template(
        "index.html",
    )

if __name__ == "__main__":
    app.run(debug=True)




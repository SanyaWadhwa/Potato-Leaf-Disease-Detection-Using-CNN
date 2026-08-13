from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("potato_model.h5", compile=False)

classes = [
"Potato___Early_blight",
"Potato___Late_blight",
"Potato___healthy"
]

# Treatment dictionary
treatment = {
"Potato___Early_blight":
"Use Mancozeb fungicide and remove infected leaves.",

"Potato___Late_blight":
"Apply Chlorothalonil fungicide and reduce moisture.",

"Potato___healthy":
"Plant is healthy. Maintain irrigation and nutrients."
}

# Description dictionary
description = {
"Potato___Early_blight":
"Early blight is a fungal disease causing dark spots on leaves.",

"Potato___Late_blight":
"Late blight spreads quickly in humid conditions.",

"Potato___healthy":
"No disease detected."
}

@app.route("/", methods=["GET","POST"])
def index():

    result=None
    confidence=None
    severity=None
    advice=None
    desc=None
    image=None

    if request.method=="POST":

        file=request.files["image"]
        path="static/uploads/"+file.filename
        file.save(path)

        img = Image.open(path).convert('RGB').resize((224,224))
        img=np.array(img)/255.0
        img=np.expand_dims(img,0)

        pred=model.predict(img)

        index=np.argmax(pred)
        result=classes[index]
        confidence=round(np.max(pred)*100,2)

        if confidence<80:
            severity="Mild"
        elif confidence<90:
            severity="Moderate"
        else:
            severity="Severe"

        advice=treatment[result]
        desc=description[result]
        image=path

    return render_template("index.html",
                           result=result,
                           confidence=confidence,
                           severity=severity,
                           advice=advice,
                           desc=desc,
                           image=image)

if __name__=="__main__":
    app.run(debug=True)
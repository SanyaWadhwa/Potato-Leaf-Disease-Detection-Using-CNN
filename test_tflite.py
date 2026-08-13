import numpy as np
from PIL import Image
import tensorflow as tf

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="potato_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

classes = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

# Give path of any test image
img_path = "leaf.jpg"   # ⚠ put your image name here

img = Image.open(img_path).convert('RGB').resize((224,224))
img_array = np.array(img, dtype=np.float32)/255.0
img_array = np.expand_dims(img_array, axis=0)

interpreter.set_tensor(input_details[0]['index'], img_array)
interpreter.invoke()

pred = interpreter.get_tensor(output_details[0]['index'])

index = np.argmax(pred)
confidence = np.max(pred) * 100

print("Disease:", classes[index])
print("Confidence:", confidence)
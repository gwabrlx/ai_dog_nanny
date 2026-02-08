# test_tflite_image.py
import tensorflow as tf
import numpy as np
from PIL import Image
import os, random

# Choose which emotion folder to test
test_folder = 'data/dog-emotions-5-classes/happy'  # ← change class if you want
files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
if not files:
    raise FileNotFoundError(f"No images found in {test_folder}")
file = random.choice(files)
img_path = os.path.join(test_folder, file)
print("Testing image:", img_path)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='image_model_quant.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Prepare image
img = Image.open(img_path).resize((160, 160))
arr = np.array(img, dtype=np.float32) / 255.0
arr = np.expand_dims(arr, axis=0)

# Run inference
interpreter.set_tensor(input_details[0]['index'], arr)
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])
pred_idx = np.argmax(output_data)

# Get class names dynamically
class_names = sorted([d.name for d in __import__('pathlib').Path('data/dog-emotions-5-classes').iterdir() if d.is_dir()])
print(f"Predicted: {class_names[pred_idx]} (confidence: {float(output_data[0][pred_idx]):.3f})")

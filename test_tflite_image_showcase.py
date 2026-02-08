import tensorflow as tf
import numpy as np
from PIL import Image
import os, random
import matplotlib.pyplot as plt
from pathlib import Path

# Load class names
data_dir = Path('data/dog-emotions-5-classes')
class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='models/image_model_quant.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Prepare subplot grid
fig, axes = plt.subplots(1, len(class_names), figsize=(16, 4))
if len(class_names) == 1:
    axes = [axes]

for ax, class_name in zip(axes, class_names):
    folder = data_dir / class_name
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    if not files:
        ax.set_title(f"{class_name}\n(no images)")
        ax.axis('off')
        continue

    # Pick a random image from each class
    file = random.choice(files)
    img_path = folder / file
    img = Image.open(img_path).resize((160, 160))
    arr = (np.array(img, dtype=np.float32) / 127.5) - 1.0  # match training normalization
    arr = np.expand_dims(arr, axis=0)

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], arr)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    pred_idx = np.argmax(output_data)
    conf = float(output_data[0][pred_idx])

    # Display image with predicted label
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(f"Pred: {class_names[pred_idx]}\n({conf:.2f})", fontsize=10)

plt.tight_layout()
plt.show()

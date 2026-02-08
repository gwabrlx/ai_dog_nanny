import tensorflow as tf
import numpy as np
import sys
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

# Load the trained model (use .keras file)
model = tf.keras.models.load_model('image_model.keras')

class_names = sorted([d.name for d in Path('data/dog-emotions-5-classes').iterdir() if d.is_dir()])


img_path = sys.argv[1]
img = Image.open(img_path).resize((160, 160))
arr = np.array(img) / 255.0

pred = model.predict(arr.reshape(1, 160, 160, 3))
idx = np.argmax(pred)
predicted_label = class_names[idx]
confidence = float(pred[0, idx])

print(f"Predicted: {predicted_label} (confidence: {confidence:.2f})")


plt.imshow(img)
plt.title(f"{predicted_label} ({confidence:.2f})")
plt.axis('off')
plt.show()

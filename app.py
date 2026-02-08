from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from playsound import playsound
import threading  

app = Flask(__name__)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='image_model_quant.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Expected image size
IMG_SIZE = input_details[0]['shape'][1]

# Class labels 
class_names = ['alert', 'angry', 'frown', 'happy', 'relax']


def play_sound(path):
    threading.Thread(target=playsound, args=(path,), daemon=True).start()

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    image = Image.open(io.BytesIO(file.read())).convert('RGB')
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    predicted_class = class_names[np.argmax(output)]
    confidence = float(np.max(output))

    # 🔊 Sound logic
    if predicted_class in ['angry', 'alert', 'frown']:
        play_sound('sounds/bark_alert.wav')
        alert_msg = "⚠️ Stress or aggression detected!"
    else:
        play_sound('sounds/calm.wav')
        alert_msg = "🐶 Dog appears calm."

    return jsonify({
        'prediction': predicted_class,
        'confidence': round(confidence, 2),
        'message': alert_msg
    })

if __name__ == '__main__':
    app.run(debug=True)

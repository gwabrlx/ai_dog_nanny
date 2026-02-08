import tensorflow as tf
import numpy as np
from playsound import playsound


interpreter = tf.lite.Interpreter(model_path='sensor_model_quant.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()


# Example sample data (replace with live data later)
sample = np.array([[0.1, -0.2, 0.05, 0.3, -0.4, 0.2]], dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], sample)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
prob_abnormal = float(output)


print(f"Abnormal probability: {prob_abnormal:.2f}")


# Simulate model prediction
predicted_emotion = "angry"  # example output from model

# Play alert sound if stress detected (angry or frown)
if predicted_emotion in ["angry", "frown"]:
    print("⚠️ Stress detected! Playing alert sound...")
    playsound("alert_sound.wav")
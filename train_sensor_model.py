import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models

# Load dataset
DATA_CSV = 'data/dog-behavior-monitoring-dataset/dog_behavior.csv'  # update filename if needed
df = pd.read_csv(DATA_CSV)

print(df.head())
print(df.columns)

# Encode labels (Normal=0, Abnormal=1)
df['label'] = df['complex_behavior'].apply(lambda x: 1 if x == 'Abnormal' else 0)

features = df[['neck_x','neck_y','neck_z','back_x','back_y','back_z']].values
labels = df['label'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build simple MLP model
model = models.Sequential([
    layers.Input(shape=(6,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

model.fit(X_train, y_train, epochs=15, batch_size=32, validation_split=0.2)

loss, acc = model.evaluate(X_test, y_test)
print('Test Accuracy:', acc)

model.save('sensor_model')
print('Saved sensor_model')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_saved_model('sensor_model')
tflite_model = converter.convert()
open('sensor_model.tflite', 'wb').write(tflite_model)
print('Saved sensor_model.tflite')

# Quantize for ESP32
converter.optimizations = [tf.lite.Optimize.DEFAULT]
quant_model = converter.convert()
open('sensor_model_quant.tflite', 'wb').write(quant_model)
print('Saved sensor_model_quant.tflite')
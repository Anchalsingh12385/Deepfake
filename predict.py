import numpy as np
import tensorflow as tf
from utils import process_file
import argparse
import os

MODEL_PATH = 'model.h5'

def load_trained_model():
    """
    Load the trained Keras model from disk.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found. Please run train.py first.")
        return None
        
    try:
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def predict_audio(file_path, model):
    """
    Predict whether a given audio file is Real or Fake.
    Returns:
        prediction_label (str): "Real" or "Fake"
        confidence (float): Confidence percentage
    """
    # 1. Extract and preprocess features using the exact same logic as training
    features = process_file(file_path, augment=False)
    
    if features is None:
        return "Error", 0.0
        
    # 2. Reshape to match the CNN input shape: (batch_size=1, width=128, height=128, channels=1)
    features = features[np.newaxis, ..., np.newaxis]
    
    # 3. Predict the probability
    prediction_prob = model.predict(features, verbose=0)[0][0]
    
    # 4. Interpret output based on the sigmoid activation
    # Label 1 mapping is "Fake" and 0 is "Real"
    if prediction_prob > 0.5:
        confidence = prediction_prob * 100
        return "Fake", confidence
    else:
        confidence = (1 - prediction_prob) * 100
        return "Real", confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict if an audio file is Real or Fake.")
    parser.add_argument('audio_file', type=str, help='Path to the audio .wav file')
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_file):
        print(f"Error: Audio file '{args.audio_file}' not found.")
        exit(1)
        
    model = load_trained_model()
    if model:
        print("Analyzing audio...")
        label, conf = predict_audio(args.audio_file, model)
        if label != "Error":
            print(f"Result: {label}")
            print(f"Confidence: {conf:.2f}%")
        else:
            print("Failed to process the audio file.")
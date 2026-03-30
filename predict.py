import numpy as np
import tensorflow as tf
from utils import load_and_preprocess_audio, process_file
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
    Predict whether a given audio file is Real or Fake using Advanced Chunking.
    """
    # 1. Extract and preprocess features using the new chunk logic
    chunks = process_file(file_path, augment=False)
    
    if not chunks:
        return "Error", 0.0, 0
        
    # 2. Reshape to match the CNN input shape
    features = np.array(chunks)[..., np.newaxis]
    
    # 3. Predict the probabilities for all overlapping chunks
    prediction_probs = model.predict(features, verbose=0)
    pred_probs = sorted([p[0] for p in prediction_probs])
    
    # Implement Trimmed Mean (Interquartile Range) to filter out Silence and Anomalies
    # Long periods of silence often evaluate to 1.0 (Fake) or 0.0 (Real) dynamically.
    # By dropping the highest 25% and lowest 25% extreme predictions, the model 
    # isolates the core active speech frequencies of the audio file.
    num_to_trim = int(len(pred_probs) * 0.25)
    
    if len(pred_probs) >= 4:
        core_probs = pred_probs[num_to_trim:-num_to_trim]
    else:
        core_probs = pred_probs
        
    avg_fake_prob = np.mean(core_probs)
    
    # 4. Interpret output based on the sigmoid activation
    if avg_fake_prob > 0.5:
        confidence = avg_fake_prob * 100
        return "Fake", confidence, len(chunks)
    else:
        confidence = (1 - avg_fake_prob) * 100
        return "Real", confidence, len(chunks)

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
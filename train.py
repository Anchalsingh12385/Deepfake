import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from utils import process_file

# Constants
DATASET_PATH = 'dataset'
REAL_DIR = os.path.join(DATASET_PATH, 'real')
FAKE_DIR = os.path.join(DATASET_PATH, 'fake')
MODEL_SAVE_PATH = 'model.h5'

def load_data():
    """
    Load audio files, extract features, apply augmentation, and assign labels.
    Label 0 for Real, 1 for Fake.
    """
    X = []
    y = []
    
    # Process Real audio (Label 0)
    print("Loading real audio files...")
    if os.path.exists(REAL_DIR):
        for filename in os.listdir(REAL_DIR):
            if filename.endswith('.wav'):
                file_path = os.path.join(REAL_DIR, filename)
                
                # 1. Original features (extracts all 4s windows from the file)
                features = process_file(file_path, augment=False)
                for f in features:
                    X.append(f)
                    y.append(0)
                    
                # 2. Augmented features
                features_aug = process_file(file_path, augment=True)
                for f in features_aug:
                    X.append(f)
                    y.append(0)
    else:
        print(f"Warning: {REAL_DIR} not found. Ensure dataset structure is correct.")

    # Process Fake audio (Label 1)
    print("Loading fake audio files...")
    if os.path.exists(FAKE_DIR):
        for filename in os.listdir(FAKE_DIR):
            if filename.endswith('.wav'):
                file_path = os.path.join(FAKE_DIR, filename)
                
                # Original features
                features = process_file(file_path, augment=False)
                for f in features:
                    X.append(f)
                    y.append(1)
                    
                # Augmented features
                features_aug = process_file(file_path, augment=True)
                for f in features_aug:
                    X.append(f)
                    y.append(1)
    else:
        print(f"Warning: {FAKE_DIR} not found. Ensure dataset structure is correct.")

    return np.array(X), np.array(y)

def build_advanced_model(input_shape=(128, 128, 1)):
    """
    State-of-the-art Deepfake Detection Model using Chunk Aggregation Pipeline.
    """
    model = Sequential([
        # 1st Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),
        
        # 2nd Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),
        
        # 3rd Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        
        # 4th Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Global Average Pooling perfectly mitigates localized frequency variance
        GlobalAveragePooling2D(),
        
        # Deep Classifier Layer
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(1, activation='sigmoid')
    ])
    
    # Compile the model
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

def plot_history(history):
    """
    Plot training and validation accuracy and loss graphs.
    """
    acc = history.history['accuracy']
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history['loss']
    val_loss = history.history.get('val_loss', [])
    
    epochs = range(1, len(acc) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training accuracy')
    if val_acc:
        plt.plot(epochs, val_acc, 'go-', label='Validation accuracy')
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'ro-', label='Training loss')
    if val_loss:
        plt.plot(epochs, val_loss, 'yo-', label='Validation loss')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_result.png')
    print("Training plots saved as 'training_result.png'")

def main():
    print("--- Starting Data Prep (CHUNK EXTRACTION) ---")
    X, y = load_data()
    if len(X) == 0:
        print("No valid audio data found. Please place .wav files in dataset/real and dataset/fake.")
        return
        
    print(f"Total processed frame SECONDS generated (Chunks): {len(X)}")
    
    # Reshape features for CNN input: (samples, x, y, channels)
    X = X[..., np.newaxis] 
    
    try:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    except ValueError as e:
        print(f"Error during split: {e}")
        return
        
    # Build Model
    model = build_advanced_model()
    model.summary()
    
    print("--- Starting Advanced Model Training Architecture ---")
    # Increase base epochs. EarlyStopping will handle ending it prematurely if needed.
    epochs = 40
    batch_size = 32
    
    # Advanced Callbacks dynamically tune hyper parameters
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5, verbose=1)
    ]
    
    history = model.fit(X_train, y_train, 
                        validation_data=(X_val, y_val), 
                        epochs=epochs, 
                        batch_size=batch_size,
                        callbacks=callbacks)
                        
    print("--- Evaluating Optimal Weights ---")
    y_pred_prob = model.predict(X_val)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    
    cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    plot_history(history)
    model.save(MODEL_SAVE_PATH)
    print(f"Model successfully saved to '{MODEL_SAVE_PATH}'")

if __name__ == '__main__':
    main()
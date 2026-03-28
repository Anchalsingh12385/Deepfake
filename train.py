import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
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
                
                # 1. Original features
                feature = process_file(file_path, augment=False)
                if feature is not None:
                    X.append(feature)
                    y.append(0)
                    
                # 2. Augmented features
                feature_aug = process_file(file_path, augment=True)
                if feature_aug is not None:
                    X.append(feature_aug)
                    y.append(0)
    else:
        print(f"Warning: {REAL_DIR} not found. Ensure dataset structure is correct.")

    # Process Fake audio (Label 1)
    print("Loading fake audio files...")
    if os.path.exists(FAKE_DIR):
        for filename in os.listdir(FAKE_DIR):
            if filename.endswith('.wav'):
                file_path = os.path.join(FAKE_DIR, filename)
                
                # 1. Original features
                feature = process_file(file_path, augment=False)
                if feature is not None:
                    X.append(feature)
                    y.append(1)
                    
                # 2. Augmented features
                feature_aug = process_file(file_path, augment=True)
                if feature_aug is not None:
                    X.append(feature_aug)
                    y.append(1)
    else:
        print(f"Warning: {FAKE_DIR} not found. Ensure dataset structure is correct.")

    return np.array(X), np.array(y)

def build_model(input_shape=(128, 128, 1)):
    """
    Build CNN model with 3 Conv2D layers, ReLU, MaxPooling, Dense, Dropout, Sigmoid.
    """
    model = Sequential([
        # 1st Convolutional Layer
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        # 2nd Convolutional Layer
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # 3rd Convolutional Layer
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flattening layer
        Flatten(),
        
        # Fully connected Dense Layers
        Dense(128, activation='relu'),
        Dropout(0.5), # Regularization to prevent overfitting
        Dense(64, activation='relu'),
        Dropout(0.3),
        
        # Final Output Layer for binary classification (Real vs Fake)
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
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'ro-', label='Training loss')
    if val_loss:
        plt.plot(epochs, val_loss, 'yo-', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_result.png')
    print("Training plots saved as 'training_result.png'")

def main():
    # 1. Load data
    print("--- Starting Data Prep ---")
    X, y = load_data()
    if len(X) == 0:
        print("No valid audio data found. Please place .wav files in dataset/real and dataset/fake.")
        return
        
    print(f"Total processed samples (including augmentation): {len(X)}")
    
    # Reshape features for CNN input: (samples, x, y, channels)
    X = X[..., np.newaxis] 
    
    # 2. Train/validation split (80% training, 20% validation)
    try:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    except ValueError as e:
        print(f"Error during split: {e}")
        print("Make sure you have enough original audio files! Data split requires at least 2 distinct files in total.")
        return
        
    # 3. Build model
    model = build_model()
    model.summary()
    
    # 4. Train model
    print("--- Starting Model Training ---")
    epochs = 15  # Easily adjustable based on dataset size
    batch_size = 32
    
    history = model.fit(X_train, y_train, 
                        validation_data=(X_val, y_val), 
                        epochs=epochs, 
                        batch_size=batch_size)
                        
    # 5. Evaluate the model
    print("--- Evaluating Model ---")
    y_pred_prob = model.predict(X_val)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    
    cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    # 6. Generate plots and save the model
    plot_history(history)
    model.save(MODEL_SAVE_PATH)
    print(f"Model successfully saved to '{MODEL_SAVE_PATH}'")

if __name__ == '__main__':
    main()
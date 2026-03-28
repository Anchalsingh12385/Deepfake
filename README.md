# 🎧 Audio Deepfake Detection Project

An end-to-end machine learning system built to detect AI-generated voice or deepfake audio. This project utilizes a Convolutional Neural Network (CNN) trained on Log-Mel Spectrograms extracted from `.wav` files.

## 📂 Project Structure

```text
Deepfake/
│
├── dataset/                 # Put your dataset here
│   ├── real/                # Contains authentic human audio (.wav)
│   └── fake/                # Contains synthetically generated audio (.wav)
│
├── utils.py                 # Core audio processing: Loading, Spectrograms, Augmentation
├── train.py                 # CNN architecture, data loading, training loop, evaluation
├── predict.py               # CLI inference script to predict on single audio files
├── app.py                   # Stunning Streamlit web app interface for Deepfake detection
├── requirements.txt         # Required Python packages
└── README.md                # Project documentation
```

## 🚀 Features

1. **Pre-processing**: Resamples audio to 16kHz, normalizes amplitude, and removes background silence.
2. **Data Augmentation**: Enhances the dataset with randomized noise addition and pitch shifting to improve model robustness.
3. **Feature Extraction**: Converts the 1D waveform into 2D Log-Mel Spectrograms (128x128).
4. **CNN Architecture**: 3-layer 2D convolutional network with MaxPooling, Dense layers, Dropout for regularization, and Binary Crossentropy loss.
5. **Modern Web App**: Clean, professional UI using Streamlit where users can test audio files.

## ⚙️ Installation Instructions

1. Ensure you have Python 3.8+ installed on your system.
2. Open your terminal in the project directory.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏋️ How to Train the Model

Before running the model, make sure you have `.wav` files inside `dataset/real` and `dataset/fake`.

Execute the following command to start training:
```bash
python train.py
```
- The script will automatically load the data, split the dataset, build the CNN model, and train it. 
- You will see training accuracy and loss printed in the console. 
- It will generate a graph (`training_result.png`) visually showing the results.
- Finally, it will save the model as `model.h5` in the root directory.

## 🔮 How to Predict Manually

You can test the trained model directly from the command line:
```bash
python predict.py "path_to_audio_file.wav"
```

## 🌐 Running the Web Application (Streamlit)

To launch the web interface for your college submission demo:
```bash
streamlit run app.py
```
This will open a highly polished interface in your web browser where you can upload audio files, play them back, and see the model's prediction along with a confidence percentage.
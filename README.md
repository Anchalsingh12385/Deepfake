# 🎧 Advanced Audio Deepfake Detection Project

An end-to-end Machine Learning system built to detect AI-generated voice or deepfake audio. This project utilizes a sophisticated Convolutional Neural Network (CNN) architecture trained on **Overlapping Log-Mel Spectrogram Chunks** extracted dynamically from `.wav` files. 

**Current Validation Accuracy:** `~98.31%`

## 📂 Project Structure

```text
Deepfake/
│
├── dataset/                 # Put your dataset here
│   ├── real/                # Contains authentic human audio (.wav)
│   └── fake/                # Contains synthetically generated audio (.wav)
│
├── utils.py                 # Core audio processing, Spectrogram chunking, Augmentation
├── train.py                 # Advanced CNN architecture, dynamic callbacks, training loop
├── predict.py               # Aggregates chunk inferences using Interquartile Trimmed Mean
├── app.py                   # Stunning Streamlit web app interface for Deepfake detection
├── requirements.txt         # Required Python packages
└── README.md                # Project documentation
```

## 🚀 Advanced Features (v2.0)

1. **Dynamic Overlapping Windowing (Chunking)**: Instead of truncating audio files, the processing pipeline slides a 4-second window across the full length of the audio track. This extracts dense overlapping spectrogram chunks, inherently multiplying the dataset size and allowing the model to analyze long audio files (like WhatsApp voice notes) perfectly.
2. **State-of-the-Art CNN Architecture**: 
   - Uses **Batch Normalization** to stabilize internal data distributions and speed up convergence.
   - Replaces traditional flatten layers with **Global Average Pooling 2D**, which heavily reduces parameter counts and acts as a structural regularizer against overfitting.
3. **Advanced Training Callbacks**: Implements dynamic hyper-parameter tuning natively via `EarlyStopping` and `ReduceLROnPlateau` parameters.
4. **Interquartile Trimmed Mean Inference**: When analyzing long clips, the inference logic natively filters out silent pauses and rare microphone pops by aggressively trimming the top 25% and bottom 25% of chunk probabilities. This isolates the core continuous speech frequencies for robust classification.
5. **Modern Web App UI**: A highly polished Streamlit UI that cleanly visualizes mathematical insights (e.g., chunk counts) alongside prediction confidence.

## ⚙️ Installation Instructions

1. Ensure you have Python 3.8+ installed on your system.
2. Open your terminal in the project directory.
3. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

## 🏋️ How to Train the Model

Place your `.wav` files inside `dataset/real` and `dataset/fake`. Execute the following command:
```bash
python train.py
```
- The script will automatically load the data, dynamically extract features, and apply data augmentation mapping.
- It will begin training with validation callbacks.
- It will generate a graph (`training_result.png`) visually showing the results.
- Finally, it saves the advanced model parameters directly to `model.h5`.

## 🔮 How to Predict Manually

You can test the trained model directly from the command line on any length of audio:
```bash
python predict.py "path_to_audio_file.wav"
```

## 🌐 Running the Web Application (Streamlit)

To launch the web interface for your university submission demo:
```bash
streamlit run app.py
```
This will open a highly polished interface in your web browser where you can dynamically upload audio files, play them back, and receive professional verifications.
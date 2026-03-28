import librosa
import numpy as np

def load_and_preprocess_audio(file_path, sr=16000):
    """
    Load an audio file, resample to 16kHz, normalize amplitude, and trim silence.
    """
    try:
        # Load and resample
        y, _ = librosa.load(file_path, sr=sr)
        
        # Trim leading and trailing silence
        y, _ = librosa.effects.trim(y)
        
        # Normalize audio amplitude
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))
            
        return y
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def add_noise(data, noise_factor=0.005):
    """
    Data augmentation: Add random white noise to the audio.
    """
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data

def pitch_shift(data, sr=16000, n_steps=2):
    """
    Data augmentation: Shift the pitch of the audio.
    """
    return librosa.effects.pitch_shift(y=data, sr=sr, n_steps=n_steps)

def extract_log_mel_spectrogram(y, sr=16000, max_pad_len=128):
    """
    Convert audio to Log-Mel Spectrogram (128x128).
    """
    # Create mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    
    # Convert to log scale
    log_mel = librosa.power_to_db(mel)
    
    # Padding or truncating to ensure 128x128 shape
    if log_mel.shape[1] < max_pad_len:
        pad_width = max_pad_len - log_mel.shape[1]
        log_mel = np.pad(log_mel, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        log_mel = log_mel[:, :max_pad_len]
        
    # Normalize spectrogram data (Min-Max normalization) to 0-1 range
    min_val = np.min(log_mel)
    max_val = np.max(log_mel)
    if max_val - min_val > 0:
        log_mel = (log_mel - min_val) / (max_val - min_val)
        
    return log_mel

def process_file(file_path, augment=False):
    """
    Complete pipeline to process a single file and return its normalized spectrogram.
    """
    y = load_and_preprocess_audio(file_path)
    if y is None:
        return None
        
    if augment:
        # Randomly choose an augmentation (None, Noise, or Pitch)
        aug_type = np.random.choice(['none', 'noise', 'pitch'])
        if aug_type == 'noise':
            y = add_noise(y)
        elif aug_type == 'pitch':
            y = pitch_shift(y)
            
    return extract_log_mel_spectrogram(y)
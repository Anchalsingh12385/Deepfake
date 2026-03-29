from pydub import AudioSegment
import os

# Convert FAKE files
fake_folder = "dataset/fake"

for file in os.listdir(fake_folder):
    if file.endswith(".mp3"):
        mp3_path = os.path.join(fake_folder, file)
        wav_path = os.path.join(fake_folder, file.replace(".mp3", ".wav"))

        sound = AudioSegment.from_mp3(mp3_path)
        sound.export(wav_path, format="wav")

print("✅ MP3 to WAV conversion done (fake folder)")

# Convert REAL files
real_folder = "dataset/real"

for file in os.listdir(real_folder):
    if file.endswith(".m4a"):
        m4a_path = os.path.join(real_folder, file)
        wav_path = os.path.join(real_folder, file.replace(".m4a", ".wav"))

        sound = AudioSegment.from_file(m4a_path, format="m4a")
        sound.export(wav_path, format="wav")

print("✅ M4A to WAV conversion done (real folder)")
import sounddevice as sd
import numpy as np
import wave
import time
import os

def record_audio(duration, sample_rate=16000, channels=1):
    """Record audio for the specified duration."""
    print(f"\nRecording for {duration} seconds...")
    print("Speak now...")
    
    # Record audio
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=channels,
        dtype='int16'
    )
    sd.wait()  # Wait until recording is finished
    
    return recording

def save_audio(recording, filename, sample_rate=16000):
    """Save the recorded audio to a WAV file."""
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 2 bytes per sample (16-bit)
        wf.setframerate(sample_rate)
        wf.writeframes(recording.tobytes())
    
    print(f"\nAudio saved to {filename}")

def main():
    # Create test_audio directory if it doesn't exist
    os.makedirs('test_audio', exist_ok=True)
    
    # Record first speaker
    print("\n=== First Speaker ===")
    print("Please speak for 5 seconds...")
    recording1 = record_audio(5)
    
    # Small pause between speakers
    time.sleep(1)
    
    # Record second speaker
    print("\n=== Second Speaker ===")
    print("Please speak for 5 seconds...")
    recording2 = record_audio(5)
    
    # Combine recordings
    combined = np.concatenate([recording1, recording2])
    
    # Save the combined recording
    output_file = 'test_audio/test_conversation.wav'
    save_audio(combined, output_file)
    
    print("\nTest audio file created successfully!")
    print(f"You can now test the diarization with:")
    print(f"python test_diarization.py {output_file}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRecording cancelled by user")
    except Exception as e:
        print(f"\nError: {e}") 
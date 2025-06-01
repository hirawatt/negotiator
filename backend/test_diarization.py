import requests
import sys
import os

def test_diarization(audio_file_path):
    """Test the diarization endpoint with an audio file."""
    if not os.path.exists(audio_file_path):
        print(f"Error: File {audio_file_path} does not exist")
        return

    url = "http://localhost:8000/transcribe-live-diarized"
    
    try:
        with open(audio_file_path, 'rb') as f:
            files = {'file': (os.path.basename(audio_file_path), f, 'audio/wav')}
            response = requests.post(url, files=files)
            
        if response.status_code == 200:
            diarized = response.json()
            print("\nDiarized Conversation:")
            print("=====================")
            for segment in diarized:
                print(f"{segment['speaker']}: {segment['text']}")
            print("=====================")
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"Error testing diarization: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_diarization.py <path_to_audio_file>")
        sys.exit(1)
        
    test_diarization(sys.argv[1]) 
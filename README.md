# Real-Time Voice Support Assistant

A full-stack web application that provides real-time voice transcription, speaker diarization, and AI-powered responses using Google Gemini and local Whisper.cpp. The app is designed for real-time support, conversation analysis, and AI assistance.

## Key Features (Summarized)

### Real-Time Voice Transcription
- **Local Whisper.cpp Integration:**
  - Transcribes audio in real time using a locally hosted Whisper.cpp binary and model.
  - Falls back to the browser's Web Speech API if Whisper is unavailable.
- **Continuous Listening:**
  - Start/stop controls for live voice capture.
  - Automatic chunking and streaming of audio for low-latency transcription.
- **Status Indicators:**
  - Real-time connection and listening status displayed in the UI.

### Speaker Diarization (Who Spoke When)
- **pyannote.audio Integration:**
  - Uploaded or live-recorded audio is processed to separate speakers (Speaker 1, 2, etc.).
  - Diarized conversation is displayed in the frontend with color-coded speaker bubbles.
- **Live Diarized Conversation:**
  - Ongoing conversation is shown with speaker labels and full conversation text.

### AI-Powered Chat & Conversation Help
- **Google Gemini Integration:**
  - User or diarized conversation text is sent to Gemini for concise, helpful responses.
  - System prompt ensures responses are clear, conversational, and concise.
- **Chat via WebSocket or HTTP:**
  - Real-time chat with the AI assistant using WebSocket for low-latency or HTTP as fallback.
- **Conversation Help Tool:**
  - Upload a conversation audio file to receive a full transcript and Gemini's summary/response.

### User Interface (Frontend)
- **Modern React UI:**
  - Built with React + TypeScript, styled for clarity and usability.
  - Live transcript, diarized conversation, and AI responses are shown in separate, scrollable panes.
- **Error Handling:**
  - Connection, transcription, and API errors are clearly displayed.
- **File Uploads:**
  - Upload audio files for transcription, diarization, and AI analysis.

### Backend (FastAPI)
- **Endpoints:**
  - `/transcribe`: Transcribe uploaded audio using Whisper.cpp.
  - `/transcribe-live-diarized`: Diarize and transcribe live audio chunks.
  - `/conversation-help`: Upload a conversation for transcript + Gemini response.
  - `/chat`: Send text to Gemini and get a response.
  - `/stream/{session_id}`: WebSocket for real-time chat.
  - `/health`: Health check for model and service status.
- **Audio Preprocessing:**
  - Converts audio to 16kHz mono PCM WAV for Whisper compatibility.
- **Model Download/Management:**
  - Automatically downloads Whisper model if missing.
- **CORS & Security:**
  - Configurable CORS for frontend-backend communication.

### Additional Details
- **Session Management:**
  - Each frontend session uses a unique session ID for WebSocket communication.
- **Extensible:**
  - Easily add new AI models or diarization pipelines.
- **Logging:**
  - Backend logs important events, errors, and model status.

---

For setup, usage, and troubleshooting, see the rest of this README below.

## Features

- Real-time voice transcription using Whisper.cpp (local) or Web Speech API (fallback)
- AI-powered responses via OpenAI GPT-3.5-Turbo
- WebSocket-based real-time communication
- Continuous listening mode with start/stop controls
- Scrollable transcript and AI response panes
- Status indicators and error handling
- Optimized for free OpenAI API (200 requests/day limit)

## Project Structure

```
├── frontend/          # React + Vite + TypeScript app
├── backend/           # FastAPI Python server
└── README.md         # This file
```

## Prerequisites

- Python 3.10+
- Node.js 18+
- NVIDIA GPU (4GB+) for Whisper.cpp (optional, falls back to Web Speech API)
- OpenAI API key

## Setup Instructions

### 1. Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Whisper.cpp Setup (Optional - for local transcription)

```bash
# Clone and build whisper.cpp
git clone https://github.com/ggerganov/whisper.cpp.git
cd whisper.cpp

# Build with CUDA support (if you have NVIDIA GPU)
make WHISPER_CUDA=1

# Or build CPU-only version
make

# Download a model (base model is good for real-time)
./models/download-ggml-model.sh base

# Copy the built whisper binary to your backend directory
cp main ../whisper-main
cd ..
```

### 3. Environment Variables

Create `.env` file in the backend directory:

```bash
cd backend
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your_openai_api_key_here
WHISPER_MODEL_PATH=./whisper.cpp/models/ggml-base.bin
WHISPER_BINARY_PATH=./whisper-main
```

### 4. Frontend Setup

```bash
cd frontend
npm install
```

## Running the Application

### Start Backend (Terminal 1)
```bash
cd backend
source venv/bin/activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Start Frontend (Terminal 2)
```bash
cd frontend
npm run dev
```

The application will be available at:
- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Documentation: http://localhost:8000/docs

## Usage

1. Open the frontend application in your browser
2. Click "Start Listening" to begin voice capture
3. Speak into your microphone
4. View real-time transcription in the transcript pane
5. AI responses will appear in the response pane
6. Click "Stop Listening" to pause voice capture

## API Endpoints

- `POST /transcribe` - Upload audio for transcription
- `POST /chat` - Send text to AI assistant
- `WebSocket /stream` - Real-time communication channel

## Troubleshooting

### Whisper.cpp Issues
- If Whisper.cpp fails to install or run, the app will automatically fall back to Web Speech API
- Ensure you have sufficient GPU memory (4GB+) for local Whisper models
- Try the CPU-only build if GPU build fails

### Microphone Issues
- Ensure microphone permissions are granted in browser
- Check browser console for detailed error messages
- Test microphone with other applications

### API Issues
- Verify OpenAI API key is correctly set in `.env`
- Monitor API usage to stay within 200 requests/day limit
- Check network connectivity for API calls

## Performance Tips

- Use smaller Whisper models (base or small) for faster real-time transcription
- Adjust audio chunk size in frontend for optimal performance
- Monitor OpenAI API usage to avoid rate limits

## License

MIT License
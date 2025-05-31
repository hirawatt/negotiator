# Real-Time Voice Support Assistant

A full-stack web application that provides real-time voice transcription and AI-powered responses using OpenAI GPT-3.5-Turbo.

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
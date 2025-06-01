from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import asyncio
import json
import os
import tempfile
import subprocess
from typing import Dict, List, Any
import logging
from dotenv import load_dotenv
import google.generativeai as genai
from pydantic import BaseModel
import aiofiles
import httpx
import requests
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import numpy as np
import soundfile as sf
from pyannote.audio import Pipeline
import torch

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration Variables ---
DEFAULT_WHISPER_MODEL_NAME = "ggml-base.en.bin"
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", DEFAULT_WHISPER_MODEL_NAME)

# Determine the script's directory to resolve relative paths correctly if .env doesn't provide absolute ones
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# WHISPER_MODEL_PATH: Prioritize .env. If not set or relative, make it absolute.
_DEFAULT_MODEL_PATH_CONSTRUCTED = os.path.join(SCRIPT_DIR, "whisper.cpp", "models", WHISPER_MODEL_NAME)
WHISPER_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", _DEFAULT_MODEL_PATH_CONSTRUCTED)
if not os.path.isabs(WHISPER_MODEL_PATH):
    WHISPER_MODEL_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, WHISPER_MODEL_PATH))

# WHISPER_MODELS_DIR: Used for download. Prioritize .env. If not set or relative, derive from WHISPER_MODEL_PATH or default.
_ENV_WHISPER_MODELS_DIR = os.getenv("WHISPER_MODELS_DIR")
if _ENV_WHISPER_MODELS_DIR:
    WHISPER_MODELS_DIR = _ENV_WHISPER_MODELS_DIR
    if not os.path.isabs(WHISPER_MODELS_DIR):
        WHISPER_MODELS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, WHISPER_MODELS_DIR))
else:
    # Default to the directory of the model path if not specified
    WHISPER_MODELS_DIR = os.path.dirname(WHISPER_MODEL_PATH)

# WHISPER_BINARY_PATH: Prioritize .env. If not set or relative, make it absolute.
_DEFAULT_BINARY_PATH_CONSTRUCTED = os.path.join(SCRIPT_DIR, "whisper.cpp", "build", "bin", "whisper-cli")
WHISPER_BINARY_PATH = os.getenv("WHISPER_BINARY_PATH", _DEFAULT_BINARY_PATH_CONSTRUCTED)
if not os.path.isabs(WHISPER_BINARY_PATH):
    WHISPER_BINARY_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, WHISPER_BINARY_PATH))

# URL to download the model from
DEFAULT_WHISPER_MODEL_URL = f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{WHISPER_MODEL_NAME}"
WHISPER_MODEL_URL = os.getenv("WHISPER_MODEL_URL", DEFAULT_WHISPER_MODEL_URL)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application lifespan startup...")
    # Ensure Whisper model directory exists
    if not os.path.exists(WHISPER_MODELS_DIR):
        try:
            os.makedirs(WHISPER_MODELS_DIR, exist_ok=True)
            logger.info(f"Created models directory: {WHISPER_MODELS_DIR}")
        except OSError as e:
            logger.error(f"Failed to create models directory {WHISPER_MODELS_DIR}: {e}")
            
    # Download Whisper model if missing
    if not os.path.exists(WHISPER_MODEL_PATH):
        logger.info(f"Whisper model not found at {WHISPER_MODEL_PATH}. Attempting download...")
        logger.info(f"Downloading from URL: {WHISPER_MODEL_URL}")
        try:
            resp = requests.get(WHISPER_MODEL_URL, stream=True, timeout=300)
            resp.raise_for_status()
            
            with open(WHISPER_MODEL_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            logger.info(f"Whisper model successfully downloaded to {WHISPER_MODEL_PATH}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to download Whisper model: {e}")
            logger.error(f"Please ensure the URL is correct and you have internet access.")
            logger.error(f"You might need to download it manually and place it at: {WHISPER_MODEL_PATH}")
        except Exception as e:
            logger.error(f"An unexpected error occurred during model download: {e}")
    else:
        logger.info(f"Whisper model found at {WHISPER_MODEL_PATH}")
    yield
    logger.info("Application lifespan shutdown...")

app = FastAPI(
    title="Voice Support Assistant API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini client
gemini_model_instance = None
try:
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        logger.warning("GEMINI_API_KEY environment variable not set. Gemini features will not work.")
    else:
        genai.configure(api_key=gemini_api_key)
        system_prompt_text = os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful voice assistant. Provide concise, clear, and helpful responses. Keep responses conversational and under 150 words when possible."
        )
        gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash") 
        
        generation_config = genai.types.GenerationConfig(
            max_output_tokens=int(os.getenv("GEMINI_MAX_TOKENS", "8192")),
            temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
        )

        gemini_model_instance = genai.GenerativeModel(
            model_name=gemini_model_name,
            system_instruction=system_prompt_text,
            generation_config=generation_config
        )
        logger.info(f"Gemini client initialized with model: {gemini_model_name}")

except Exception as e:
    logger.error(f"Failed to initialize Gemini client: {e}")
    gemini_model_instance = None

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        logger.info(f"Client {session_id} connected via WebSocket.")

    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
            logger.info(f"Client {session_id} disconnected from WebSocket.")

    async def send_personal_message(self, message: dict, session_id: str):
        if session_id in self.active_connections:
            websocket = self.active_connections[session_id]
            try:
                await websocket.send_text(json.dumps(message))
            except WebSocketDisconnect:
                logger.warning(f"WebSocket disconnected for {session_id} before message could be sent.")
                self.disconnect(session_id)
            except Exception as e:
                logger.error(f"Error sending WebSocket message to {session_id}: {e}")

manager = ConnectionManager()

# Pydantic models
class ChatRequest(BaseModel):
    message: str
    session_id: str

class TranscriptionResponse(BaseModel):
    text: str
    success: bool
    error: str = None

class ChatResponse(BaseModel):
    response: str
    success: bool
    error: str = None

class ConversationHelpResponse(BaseModel):
    transcription: str
    ai_response: str
    success: bool
    error: str | None = None

class DiarizedUtterance(BaseModel):
    speaker: str
    text: str

# Whisper transcription function
async def transcribe_with_whisper(audio_file_path: str) -> str:
    """Transcribe audio using local Whisper.cpp"""
    if not os.path.exists(WHISPER_BINARY_PATH):
        logger.error(f"Whisper binary not found at {WHISPER_BINARY_PATH}")
        raise FileNotFoundError(f"Whisper binary not found at {WHISPER_BINARY_PATH}")
    
    if not os.path.exists(WHISPER_MODEL_PATH):
        logger.error(f"Whisper model not found at {WHISPER_MODEL_PATH}. It might not have been downloaded correctly.")
        raise FileNotFoundError(f"Whisper model not found at {WHISPER_MODEL_PATH}")
    
    output_txt_path = audio_file_path + ".txt"

    cmd = [
        WHISPER_BINARY_PATH,
        "-m", WHISPER_MODEL_PATH,
        "-f", audio_file_path,
        "--output-txt",
        "--no-timestamps",
        "-t", os.getenv("WHISPER_THREADS", "4"),
    ]
    if "en" in WHISPER_MODEL_NAME:
        cmd.extend(["-l", "en"])

    logger.info(f"Running Whisper command: {' '.join(cmd)}")
    
    process = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=os.path.dirname(WHISPER_BINARY_PATH),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    
    stdout, stderr = await process.communicate()

    stdout_decoded = stdout.decode().strip()
    stderr_decoded = stderr.decode().strip()

    if stdout_decoded:
        logger.info(f"Whisper stdout: {stdout_decoded}")
    if stderr_decoded:
        if process.returncode == 0:
            logger.warning(f"Whisper stderr (process succeeded): {stderr_decoded}")
        else:
            logger.error(f"Whisper stderr (process failed): {stderr_decoded}")
    
    if process.returncode != 0:
        logger.error(f"Whisper process failed with code {process.returncode}.")
        raise Exception(f"Whisper transcription failed: {stderr_decoded}")
    
    if os.path.exists(output_txt_path):
        async with aiofiles.open(output_txt_path, 'r', encoding='utf-8') as f:
            transcription = await f.read()
        try:
            os.remove(output_txt_path)
        except OSError as e:
            logger.warning(f"Could not remove temporary transcription file {output_txt_path}: {e}")
        return transcription.strip()
    else:
        logger.warning(f"Whisper output .txt file not found at {output_txt_path}.")
        if not stdout_decoded and not stderr_decoded:
            logger.warning("Whisper produced no output on stdout, stderr, and no .txt file. Audio might be silent or too short.")
        return stdout_decoded

async def convert_audio_to_wav_pcm(input_path: str, output_path: str) -> bool:
    """Converts audio file to 16kHz 16-bit mono PCM WAV using ffmpeg."""
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        output_path
    ]
    logger.info(f"Running ffmpeg command: {' '.join(ffmpeg_cmd)}")
    try:
        process = await asyncio.create_subprocess_exec(
            *ffmpeg_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        if process.returncode == 0:
            logger.info(f"ffmpeg conversion successful: {output_path}")
            return True
        else:
            logger.error(f"ffmpeg conversion failed for {input_path}. Return code: {process.returncode}")
            logger.error(f"ffmpeg stdout: {stdout.decode().strip()}")
            logger.error(f"ffmpeg stderr: {stderr.decode().strip()}")
            return False
    except FileNotFoundError:
        logger.error("ffmpeg command not found. Please ensure ffmpeg is installed and in your PATH.")
        return False
    except Exception as e:
        logger.error(f"An exception occurred during ffmpeg conversion: {e}")
        return False

@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    """Transcribe uploaded audio file using local Whisper.cpp"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    _, ext = os.path.splitext(file.filename)
    if not ext:
        ext = ".wav"
        logger.warning(f"File has no extension, assuming {ext} for temporary storage.")

    original_temp_audio_file_path = None
    converted_temp_audio_file_path = None
    transcription_successful = False
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio_file:
            content = await file.read()
            temp_audio_file.write(content)
            original_temp_audio_file_path = temp_audio_file.name
        logger.info(f"Original audio file saved temporarily to {original_temp_audio_file_path}")

        converted_temp_audio_file_path = original_temp_audio_file_path + "_16khz_mono.wav"
        conversion_ok = await convert_audio_to_wav_pcm(original_temp_audio_file_path, converted_temp_audio_file_path)

        if not conversion_ok:
            logger.error("Audio conversion failed. Cannot proceed with transcription.")
            return TranscriptionResponse(text="", success=False, error="Audio conversion failed. Please check server logs.")

        logger.info(f"Attempting transcription on converted file: {converted_temp_audio_file_path}")
        transcription_text = await transcribe_with_whisper(converted_temp_audio_file_path)
        logger.info(f"Raw transcription output: '{transcription_text}'")
        
        if transcription_text and transcription_text.strip():
            transcription_successful = True
            logger.info(f"Transcription successful with text: '{transcription_text.strip()}'")
            return TranscriptionResponse(text=transcription_text.strip(), success=True)
        else:
            logger.warning("Transcription resulted in empty text.")
            return TranscriptionResponse(text="", success=False, error="Transcription resulted in empty text or failed silently.")
        
    except FileNotFoundError as e:
        logger.error(f"Transcription resource missing: {e}")
        return TranscriptionResponse(text="", success=False, error=f"Server configuration error: {e}")
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return TranscriptionResponse(text="", success=False, error=f"Transcription failed: {str(e)}")
    finally:
        if original_temp_audio_file_path and os.path.exists(original_temp_audio_file_path):
            try:
                os.remove(original_temp_audio_file_path)
                logger.info(f"Cleaned up original temporary audio file: {original_temp_audio_file_path}")
            except OSError as e:
                logger.warning(f"Could not remove original temporary audio file {original_temp_audio_file_path}: {e}")
        
        if converted_temp_audio_file_path and os.path.exists(converted_temp_audio_file_path):
            if transcription_successful:
                try:
                    os.remove(converted_temp_audio_file_path)
                    logger.info(f"Cleaned up converted temporary audio file: {converted_temp_audio_file_path}")
                except OSError as e:
                    logger.warning(f"Could not remove converted temporary audio file {converted_temp_audio_file_path}: {e}")
            else:
                logger.warning(f"Preserving problematic (converted) audio file for inspection: {converted_temp_audio_file_path}")

@app.post("/conversation-help", response_model=ConversationHelpResponse)
async def conversation_help_endpoint(file: UploadFile = File(...)):
    """Accepts a conversation audio file, transcribes it, and gets Gemini assistance."""
    if not file.filename:
        return ConversationHelpResponse(transcription="", ai_response="", success=False, error="No file provided.")

    _, ext = os.path.splitext(file.filename)
    if not ext:
        ext = ".wav"
        logger.warning(f"File has no extension, assuming {ext} for temporary storage.")

    original_temp_audio_file_path = None
    converted_temp_audio_file_path = None
    transcription_successful = False
    transcription_text = ""
    ai_response_text = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio_file:
            content = await file.read()
            temp_audio_file.write(content)
            original_temp_audio_file_path = temp_audio_file.name
        logger.info(f"Original conversation audio file saved temporarily to {original_temp_audio_file_path}")

        converted_temp_audio_file_path = original_temp_audio_file_path + "_16khz_mono.wav"
        conversion_ok = await convert_audio_to_wav_pcm(original_temp_audio_file_path, converted_temp_audio_file_path)

        if not conversion_ok:
            logger.error("Audio conversion failed. Cannot proceed with transcription.")
            return ConversationHelpResponse(transcription="", ai_response="", success=False, error="Audio conversion failed. Please check server logs.")

        logger.info(f"Attempting transcription on converted file: {converted_temp_audio_file_path}")
        transcription_text = await transcribe_with_whisper(converted_temp_audio_file_path)
        logger.info(f"Raw transcription output: '{transcription_text}'")

        if transcription_text and transcription_text.strip():
            transcription_successful = True
            logger.info(f"Transcription successful with text: '{transcription_text.strip()}'")
        else:
            logger.warning("Transcription resulted in empty text.")
            return ConversationHelpResponse(transcription="", ai_response="", success=False, error="Transcription resulted in empty text or failed silently.")

        # Send transcription to Gemini for assistance
        if not gemini_model_instance:
            logger.error("Gemini client is not initialized. Cannot process help request.")
            return ConversationHelpResponse(transcription=transcription_text, ai_response="", success=False, error="Gemini service not configured on server.")
        try:
            ai_response_text = await chat_with_gemini(transcription_text)
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return ConversationHelpResponse(transcription=transcription_text, ai_response="", success=False, error=f"Gemini error: {str(e)}")

        return ConversationHelpResponse(transcription=transcription_text, ai_response=ai_response_text, success=True)

    except Exception as e:
        logger.error(f"Conversation help failed: {e}")
        return ConversationHelpResponse(transcription="", ai_response="", success=False, error=f"Error: {str(e)}")
    finally:
        if original_temp_audio_file_path and os.path.exists(original_temp_audio_file_path):
            try:
                os.remove(original_temp_audio_file_path)
                logger.info(f"Cleaned up original temporary audio file: {original_temp_audio_file_path}")
            except OSError as e:
                logger.warning(f"Could not remove original temporary audio file {original_temp_audio_file_path}: {e}")
        if converted_temp_audio_file_path and os.path.exists(converted_temp_audio_file_path):
            if transcription_successful:
                try:
                    os.remove(converted_temp_audio_file_path)
                    logger.info(f"Cleaned up converted temporary audio file: {converted_temp_audio_file_path}")
                except OSError as e:
                    logger.warning(f"Could not remove converted temporary audio file {converted_temp_audio_file_path}: {e}")
            else:
                logger.warning(f"Preserving problematic (converted) audio file for inspection: {converted_temp_audio_file_path}")

@app.post("/transcribe-live-diarized")
async def transcribe_live_diarized(file: UploadFile = File(...)):
    """Transcribe uploaded audio and return diarized conversation using pyannote-audio."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    _, ext = os.path.splitext(file.filename)
    if not ext:
        ext = ".wav"

    original_temp_audio_file_path = None
    converted_temp_audio_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio_file:
            content = await file.read()
            temp_audio_file.write(content)
            original_temp_audio_file_path = temp_audio_file.name

        converted_temp_audio_file_path = original_temp_audio_file_path + "_16khz_mono.wav"
        conversion_ok = await convert_audio_to_wav_pcm(original_temp_audio_file_path, converted_temp_audio_file_path)
        if not conversion_ok:
            return JSONResponse(status_code=500, content={"error": "Audio conversion failed."})

        # Use pyannote-audio for diarization
        hf_token = os.getenv("HUGGINGFACE_TOKEN")
        if not hf_token:
            return JSONResponse(status_code=500, content={"error": "HUGGINGFACE_TOKEN not set in environment."})

        logger.info("Initializing pyannote diarization pipeline...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        logger.info("Running diarization on audio file...")
        diarization = pipeline(converted_temp_audio_file_path)

        # Build a mapping from pyannote speaker labels to Speaker 1, 2, ...
        unique_speakers = sorted({label for _, _, label in diarization.itertracks(yield_label=True)})
        speaker_mapping = {label: f"Speaker {i+1}" for i, label in enumerate(unique_speakers)}

        # Read the audio file as numpy array
        audio_data, sample_rate = sf.read(converted_temp_audio_file_path)
        diarized = []
        for segment, _, speaker in diarization.itertracks(yield_label=True):
            start_sample = int(segment.start * sample_rate)
            end_sample = int(segment.end * sample_rate)
            segment_audio = audio_data[start_sample:end_sample]
            # Save segment to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as seg_file:
                sf.write(seg_file.name, segment_audio, sample_rate)
                seg_path = seg_file.name
            # Transcribe segment
            try:
                text = await transcribe_with_whisper(seg_path)
            except Exception as e:
                logger.error(f"Failed to transcribe segment: {e}")
                text = "(Transcription failed)"
            finally:
                try:
                    os.remove(seg_path)
                except Exception:
                    pass
            diarized.append({
                "speaker": speaker_mapping.get(speaker, "Unknown"),
                "text": text.strip(),
                "start_time": float(f"{segment.start:.2f}"),
                "end_time": float(f"{segment.end:.2f}")
            })
        logger.info(f"Successfully processed {len(diarized)} diarized segments")
        logger.info(f"Speaker mapping: {speaker_mapping}")
        return diarized
    except Exception as e:
        logger.error(f"Diarized transcription failed: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if original_temp_audio_file_path and os.path.exists(original_temp_audio_file_path):
            try:
                os.remove(original_temp_audio_file_path)
            except OSError:
                pass
        if converted_temp_audio_file_path and os.path.exists(converted_temp_audio_file_path):
            try:
                os.remove(converted_temp_audio_file_path)
            except OSError:
                pass

@app.post("/print-conversation")
async def print_conversation_endpoint(data: dict = Body(...)):
    text = data.get("text", "")
    if text:
        print("\n===== LIVE FULL CONVERSATION =====\n" + text + "\n===============================\n", flush=True)
        logger.info(f"Full conversation: {text}")
    return {"success": True}

# Chat with Gemini
async def chat_with_gemini(message: str) -> str:
    """Get response from Google Gemini model"""
    if not gemini_model_instance:
        logger.error("Gemini client is not initialized. Cannot process chat request.")
        raise Exception("Gemini client not available.")
    try:
        logger.debug(f"Sending to Gemini: {message}")
        response = await asyncio.to_thread(
            gemini_model_instance.generate_content,
            message
        )
        ai_text_response = response.text
        logger.debug(f"Received from Gemini: {ai_text_response}")
        return ai_text_response
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        if hasattr(e, 'response') and hasattr(e.response, 'prompt_feedback'):
            logger.error(f"Gemini prompt feedback: {e.response.prompt_feedback}")
        raise

@app.get("/")
async def root():
    return {"message": "Voice Support Assistant API is running"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Send message to AI assistant and get response"""
    try:
        if not request.message.strip():
            return ChatResponse(response="", success=False, error="Message cannot be empty")
        
        if not gemini_model_instance:
             return ChatResponse(response="", success=False, error="Gemini service not configured on server.")

        ai_response_text = await chat_with_gemini(request.message)
        logger.info(f"AI response for session {request.session_id}: {ai_response_text}")
        return ChatResponse(response=ai_response_text, success=True)
        
    except Exception as e:
        logger.error(f"Chat processing error for session {request.session_id}: {e}")
        return ChatResponse(response="", success=False, error=f"Error processing chat: {str(e)}")

@app.websocket("/stream/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time communication"""
    await manager.connect(websocket, session_id)
    
    try:
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            message_type = message_data.get("type")
            
            logger.debug(f"WebSocket received from {session_id}: type='{message_type}', data='{message_data}'")

            if message_type == "chat":
                user_message = message_data.get("message", "")
                logger.info(f"Received chat message: {user_message}")
                if not user_message.strip():
                    await manager.send_personal_message({
                        "type": "error",
                        "message": "Cannot process empty message."
                    }, session_id)
                    continue

                if not gemini_model_instance:
                    await manager.send_personal_message({
                        "type": "error",
                        "message": "AI service not configured on server."
                    }, session_id)
                    continue
                
                try:
                    await manager.send_personal_message({
                        "type": "status",
                        "message": "AI is thinking..."
                    }, session_id)
                    
                    ai_response = await chat_with_gemini(user_message)
                    logger.info(f"AI response via WebSocket: {ai_response}")
                    
                    await manager.send_personal_message({
                        "type": "ai_response",
                        "message": ai_response,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }, session_id)
                    
                except Exception as e:
                    logger.error(f"Error processing chat message via WebSocket for {session_id}: {e}")
                    await manager.send_personal_message({
                        "type": "error",
                        "message": f"Error processing your request: {str(e)}"
                    }, session_id)
            
            elif message_type == "audio_chunk":
                logger.info(f"Received audio_chunk from {session_id} (feature not fully implemented).")
                await manager.send_personal_message({
                    "type": "status",
                    "message": "Audio chunk received (streaming transcription not yet fully supported via this path)."
                }, session_id)

            else:
                logger.warning(f"Received unknown message type '{message_type}' from {session_id}")
                await manager.send_personal_message({
                    "type": "error",
                    "message": f"Unknown message type: {message_type}"
                }, session_id)
                
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for session {session_id} (client closed connection).")
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON received via WebSocket from {session_id}.")
    except Exception as e:
        logger.error(f"Unexpected WebSocket error for {session_id}: {e}")
    finally:
        manager.disconnect(session_id)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    whisper_model_exists = os.path.exists(WHISPER_MODEL_PATH)
    whisper_binary_exists = os.path.exists(WHISPER_BINARY_PATH)
    gemini_ok = gemini_model_instance is not None
    
    return {
        "status": "healthy" if whisper_model_exists and whisper_binary_exists and gemini_ok else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": {
            "local_whisper_model": {"available": whisper_model_exists, "path": WHISPER_MODEL_PATH},
            "local_whisper_binary": {"available": whisper_binary_exists, "path": WHISPER_BINARY_PATH},
            "gemini_integration": {"configured": gemini_ok}
        },
        "endpoints": {
            "root": "/",
            "transcribe_audio": "/transcribe (POST, multipart/form-data with 'file')",
            "chat_with_ai": "/chat (POST, JSON body: {'message': str, 'session_id': str})",
            "realtime_stream": "/stream/{session_id} (WebSocket)",
            "api_docs": app.docs_url or "/docs",
            "api_redoc": app.redoc_url or "/redoc"
        }
    }

if __name__ == "__main__":
    import uvicorn
    server_host = os.getenv("HOST", "0.0.0.0")
    server_port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()

    uvicorn.run(app, host=server_host, port=server_port, log_level=log_level)

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Mic, MicOff, AlertCircle, CheckCircle } from 'lucide-react';
import { v4 as uuidv4 } from 'uuid';
import './App.css'; // Import your CSS styles

interface Message {
  id: string;
  type: 'user' | 'ai' | 'status' | 'error';
  content: string;
  timestamp: number;
}

interface VoiceAssistantProps {}

const VoiceAssistant: React.FC<VoiceAssistantProps> = () => {
  // State management
  const [isListening, setIsListening] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [currentTranscript, setCurrentTranscript] = useState('');
  const [status, setStatus] = useState<string>('Ready');
  const [isConnected, setIsConnected] = useState(false);
  const [sessionId] = useState(() => uuidv4());
  const [useWebSpeech, setUseWebSpeech] = useState(false);

  // Refs
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const websocketRef = useRef<WebSocket | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // WebSocket connection
  const connectWebSocket = useCallback(() => {
    const ws = new WebSocket(`ws://localhost:8000/stream/${sessionId}`);
    
    ws.onopen = () => {
      setIsConnected(true);
      setStatus('Connected');
      console.log('WebSocket connected');
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      
      if (data.type === 'ai_response') {
        addMessage('ai', data.message);
        setStatus('Ready');
      } else if (data.type === 'status') {
        setStatus(data.message);
      } else if (data.type === 'error') {
        addMessage('error', data.message);
        setStatus('Error occurred');
      }
    };

    // Log why the socket closed
    ws.onclose = (event) => {
      console.warn(
        `WebSocket closed (readyState=${ws.readyState}). ` +
        `Code=${event.code}, Reason="${event.reason}"`
      );
      setIsConnected(false);
      setStatus('Disconnected');
    };

    ws.onerror = (error) => {
      console.error('WebSocket error event:', error);
      setStatus('Connection error');
    };

    websocketRef.current = ws;
  }, [sessionId]);

  // Initialize Web Speech API
  const initializeWebSpeech = useCallback(() => {
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      const recognition = new SpeechRecognition();
      
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';

      recognition.onstart = () => {
        setStatus('Listening...');
      };

      recognition.onresult = (event) => {
        let transcript = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          transcript += event.results[i][0].transcript;
        }
        setCurrentTranscript(transcript);
        
        // Send final results to AI
        if (event.results[event.results.length - 1].isFinal && transcript.trim()) {
          sendToAI(transcript);
          setCurrentTranscript('');
        }
      };

      recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        setStatus(`Speech error: ${event.error}`);
      };

      recognition.onend = () => {
        if (isListening) {
          // Restart recognition if still listening
          recognition.start();
        }
      };

      recognitionRef.current = recognition;
      return true;
    }
    return false;
  }, [isListening]);

  // Add message to chat
  const addMessage = (type: Message['type'], content: string) => {
    const newMessage: Message = {
      id: uuidv4(),
      type,
      content,
      timestamp: Date.now()
    };
    setMessages(prev => [...prev, newMessage]);
  };

  // Send transcript to AI via WebSocket
  const sendToAI = async (transcript: string) => {
    if (!transcript.trim()) return;

    addMessage('user', transcript);
    console.log('Sending transcript to AI:', transcript);
    
    if (websocketRef.current && websocketRef.current.readyState === WebSocket.OPEN) {
      websocketRef.current.send(JSON.stringify({
        type: 'chat',
        message: transcript
      }));
    } else {
      // Fallback to HTTP API
      try {
        const response = await fetch('http://localhost:8000/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: transcript, session_id: sessionId })
        });
        
        const data = await response.json();
        console.log('AI response:', data);
        if (data.success) {
          addMessage('ai', data.response);
        } else {
          addMessage('error', data.error || 'Failed to get AI response');
        }
      } catch (error: any) {
        const msg = error?.message || 'Unknown network error';
        addMessage('error', `Chat API error: ${msg}`);
        addMessage('error', 'Network error occurred');
      }
    }
  };

  // Handle audio recording for Whisper
  const startAudioRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      
      mediaRecorder.ondataavailable = (event) => {
        audioChunksRef.current.push(event.data);
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/wav' });
        audioChunksRef.current = [];
        
        // Send to backend for Whisper transcription
        const formData = new FormData();
        formData.append('file', audioBlob, 'audio.wav');
        
        try {
          const response = await fetch('http://localhost:8000/transcribe', {
            method: 'POST',
            body: formData
          });
          
          const data = await response.json();
          console.log('Transcription result:', data);
          if (data.success && data.text.trim()) {
            // show the raw transcription
            addMessage('status', `Transcribed: ${data.text}`);
            sendToAI(data.text);
          } else {
            // any kind of failure
            const errMsg = data.error || 'Transcription failed';
            addMessage('error', errMsg);
            // if whisper truly unavailable, fallback
            if (data.error?.includes('Whisper unavailable')) {
              setUseWebSpeech(true);
              if (initializeWebSpeech()) {
                setStatus('Switched to Web Speech API');
              }
            }
          }
        } catch (error: any) {
          // network or unexpected errors
          const msg = error?.message || 'Unknown error';
          addMessage('error', `Transcription error: ${msg}`);
          console.error('Transcription error:', error);
          setStatus('Transcription failed');
        }
      };

      mediaRecorderRef.current = mediaRecorder;
      mediaRecorder.start();
      
      // Record in chunks for real-time processing
      const recordingInterval = setInterval(() => {
        if (mediaRecorder.state === 'recording') {
          mediaRecorder.stop();
          setTimeout(() => {
            if (isListening) {
              mediaRecorder.start();
            }
          }, 100);
        }
      }, 3000); // 3-second chunks

      return () => {
        clearInterval(recordingInterval);
        stream.getTracks().forEach(track => track.stop());
      };
    } catch (error) {
      console.error('Error accessing microphone:', error);
      setStatus('Microphone access denied');
      return null;
    }
  };

  // Start/stop listening
  const toggleListening = async () => {
    if (isListening) {
      // Stop listening
      setIsListening(false);
      setStatus('Stopped');
      
      if (useWebSpeech && recognitionRef.current) {
        recognitionRef.current.stop();
      } else if (mediaRecorderRef.current) {
        mediaRecorderRef.current.stop();
      }
    } else {
      // Start listening
      setIsListening(true);
      setMessages([]); // Clear previous messages
      
      if (useWebSpeech && recognitionRef.current) {
        recognitionRef.current.start();
      } else {
        // Try Whisper first, fall back to Web Speech API
        const cleanup = await startAudioRecording();
        if (!cleanup && !useWebSpeech) {
          setUseWebSpeech(true);
          if (initializeWebSpeech()) {
            recognitionRef.current?.start();
          }
        }
      }
    }
  };

  // Auto-scroll messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Initialize WebSocket and Web Speech API
  useEffect(() => {
    connectWebSocket();
    initializeWebSpeech();

    return () => {
      if (websocketRef.current) {
        websocketRef.current.close();
      }
      if (recognitionRef.current) {
        recognitionRef.current.stop();
      }
    };
  }, [connectWebSocket, initializeWebSpeech]);

  return (
    <div className="voice-assistant">
      <div className="header">
        <h1>🎤 Voice Support Assistant</h1>
        <div className="connection-status">
          {isConnected ? (
            <div className="status-indicator connected">
              <CheckCircle size={16} />
              <span>Connected</span>
            </div>
          ) : (
            <div className="status-indicator disconnected">
              <AlertCircle size={16} />
              <span>Disconnected</span>
            </div>
          )}
        </div>
      </div>

      <div className="main-content">
        {/* Control Panel */}
        <div className="control-panel">
          <button
            onClick={toggleListening}
            className={`listen-button ${isListening ? 'listening' : ''}`}
            disabled={!isConnected}
          >
            {isListening ? <MicOff size={24} /> : <Mic size={24} />}
            {isListening ? 'Stop Listening' : 'Start Listening'}
          </button>
          
          <div className="status-display">
            <strong>Status:</strong> {status}
          </div>
          
          {useWebSpeech && (
            <div className="mode-indicator">
              Using Web Speech API (Whisper unavailable)
            </div>
          )}
        </div>

        {/* Live Transcript */}
        {currentTranscript && (
          <div className="live-transcript">
            <h3>Live Transcript:</h3>
            <p>{currentTranscript}</p>
          </div>
        )}

        {/* Chat Messages */}
        <div className="chat-container">
          <div className="messages-container">
            {messages.map((message) => (
              <div key={message.id} className={`message ${message.type}`}>
                <div className="message-content">
                  <strong>
                    {message.type === 'user' ? '👤 You' : 
                     message.type === 'ai' ? '🤖 Assistant' : 
                     message.type === 'error' ? '❌ Error' : 'ℹ️ Status'}:
                  </strong>
                  <p>{message.content}</p>
                </div>
                <div className="message-timestamp">
                  {new Date(message.timestamp).toLocaleTimeString()}
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>
        </div>
      </div>
    </div>
  );
};

function App() {
  return (
    <div className="App">
      <VoiceAssistant />
    </div>
  );
}

export default App;

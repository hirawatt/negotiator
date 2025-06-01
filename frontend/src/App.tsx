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

interface DiarizedUtterance {
  speaker: string;
  text: string;
  start_time: number;
  end_time: number;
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
  const [conversationTranscript, setConversationTranscript] = useState<string>("");
  const [geminiResponse, setGeminiResponse] = useState<string>("");
  const [convHelpLoading, setConvHelpLoading] = useState(false);
  const [convHelpError, setConvHelpError] = useState<string | null>(null);
  const [diarizedConversation, setDiarizedConversation] = useState<DiarizedUtterance[]>([]);
  const [diarizationLoading, setDiarizationLoading] = useState(false);
  const [fullConversationText, setFullConversationText] = useState('');

  // Refs
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const websocketRef = useRef<WebSocket | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const isListeningRef = useRef(isListening);
  useEffect(() => {
    isListeningRef.current = isListening;
  }, [isListening]);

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
      } catch {
        const msg = 'Unknown network error';
        addMessage('error', `Chat API error: ${msg}`);
        addMessage('error', 'Network error occurred');
      }
    }
  };

  // Handle audio recording for diarization
  const startAudioRecordingWithDiarization = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;

      // Helper to start a new chunk
      const startChunk = () => {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'recording') {
          mediaRecorderRef.current.start();
          // Stop after 4 seconds
          setTimeout(() => {
            if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
              mediaRecorderRef.current.stop();
            }
          }, 4000);
        }
      };

      mediaRecorder.ondataavailable = async (event) => {
        const audioBlob = event.data;
        // Send to backend for diarized transcription
        const formData = new FormData();
        formData.append('file', audioBlob, 'audio.wav');
        setDiarizationLoading(true);
        try {
          const response = await fetch('http://localhost:8000/transcribe-live-diarized', {
            method: 'POST',
            body: formData
          });
          if (response.ok) {
            const diarized = await response.json();
            if (Array.isArray(diarized)) {
              setDiarizedConversation(prev => {
                const updated = [...prev, ...diarized];
                // Update full conversation text
                const fullText = updated.map(u => u.text).join(' ');
                setFullConversationText(fullText);
                // Print in browser console
                console.log('Live Conversation:', fullText);
                // Print in terminal via backend
                fetch('http://localhost:8000/print-conversation', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ text: fullText })
                });
                return updated;
              });
            }
          }
        } finally {
          setDiarizationLoading(false);
        }
      };

      mediaRecorder.onstop = () => {
        // If still listening, start a new chunk
        if (isListeningRef.current) {
          startChunk();
        } else {
          stream.getTracks().forEach(track => track.stop());
        }
      };

      // Start the first chunk
      startChunk();

      return () => {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
          mediaRecorderRef.current.stop();
        }
        stream.getTracks().forEach(track => track.stop());
      };
    } catch {
      setStatus('Microphone access denied');
      return null;
    }
  };

  // Handle conversation audio upload
  const handleConversationAudioUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setConvHelpLoading(true);
    setConvHelpError(null);
    setConversationTranscript("");
    setGeminiResponse("");
    try {
      const formData = new FormData();
      formData.append('file', file);
      const response = await fetch('http://localhost:8000/conversation-help', {
        method: 'POST',
        body: formData
      });
      const data = await response.json();
      if (data.success) {
        setConversationTranscript(data.transcription);
        setGeminiResponse(data.ai_response);
      } else {
        setConvHelpError(data.error || 'Failed to process conversation.');
      }
    } catch {
      setConvHelpError('Network error.');
    } finally {
      setConvHelpLoading(false);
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
      setDiarizedConversation([]); // Clear previous diarized conversation
      
      if (useWebSpeech && recognitionRef.current) {
        recognitionRef.current.start();
      } else {
        // Use diarization-enabled recording
        const cleanup = await startAudioRecordingWithDiarization();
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

  // Format timestamp to MM:SS format
  const formatTimestamp = (seconds: number): string => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    const ms = Math.floor((seconds % 1) * 100);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(2, '0')}`;
  };

  // Get speaker color based on speaker number
  const getSpeakerColor = (speaker: string): string => {
    const speakerNum = speaker.replace(/\D/g, '');
    switch (speakerNum) {
      case '1':
        return 'linear-gradient(135deg, #3b82f6, #1d4ed8)';
      case '2':
        return 'linear-gradient(135deg, #f59e42, #fbbf24)';
      case '3':
        return 'linear-gradient(135deg, #10b981, #059669)';
      case '4':
        return 'linear-gradient(135deg, #8b5cf6, #6d28d9)';
      default:
        return 'linear-gradient(135deg, #6b7280, #4b5563)';
    }
  };

  // Get speaker alignment
  const getSpeakerAlignment = (speaker: string): string => {
    const speakerNum = speaker.replace(/\D/g, '');
    return speakerNum === '1' ? 'flex-end' : 'flex-start';
  };

  // Get speaker display name
  const getSpeakerDisplayName = (speaker: string): string => {
    if (speaker === 'Unknown') return 'Unknown Speaker';
    const speakerNum = speaker.replace(/\D/g, '');
    return `Speaker ${speakerNum}`;
  };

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

        {/* Live Diarized Conversation Section */}
        <div className="diarized-conversation-section" style={{ marginBottom: '2rem', padding: '2rem', background: 'rgba(255,255,255,0.08)', borderRadius: 16 }}>
          <h2 style={{ color: '#fbbf24', marginBottom: 12 }}>Live Conversation (Speaker Separated)</h2>
          {diarizationLoading && <div style={{ color: '#a5b4fc', marginBottom: 8 }}>Processing audio chunk...</div>}
          {diarizedConversation.length > 0 ? (
            <div className="diarized-messages-container" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {diarizedConversation.map((utter, idx) => (
                <div key={idx} className={`message diarized-message speaker${utter.speaker.replace(/\D/g, '')}`}
                  style={{
                    background: getSpeakerColor(utter.speaker),
                    color: 'white',
                    borderRadius: 12,
                    padding: 12,
                    maxWidth: '80%',
                    alignSelf: getSpeakerAlignment(utter.speaker),
                    position: 'relative',
                    boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
                  }}
                >
                  <div style={{ 
                    display: 'flex', 
                    justifyContent: 'space-between', 
                    alignItems: 'center',
                    marginBottom: 4,
                    fontSize: '0.9em',
                    opacity: 0.9,
                    borderBottom: '1px solid rgba(255,255,255,0.2)',
                    paddingBottom: 4
                  }}>
                    <strong>{getSpeakerDisplayName(utter.speaker)}</strong>
                    <span style={{ 
                      fontSize: '0.85em',
                      background: 'rgba(0,0,0,0.2)',
                      padding: '2px 6px',
                      borderRadius: 4
                    }}>
                      {formatTimestamp(utter.start_time)} - {formatTimestamp(utter.end_time)}
                    </span>
                  </div>
                  <div style={{ 
                    fontSize: '1.1em',
                    lineHeight: 1.4,
                    wordBreak: 'break-word'
                  }}>{utter.text}</div>
                </div>
              ))}
            </div>
          ) : (
            <div style={{ 
              color: '#e5e7eb',
              textAlign: 'center',
              padding: '2rem',
              background: 'rgba(255,255,255,0.05)',
              borderRadius: 8
            }}>
              No conversation yet. Click Start Listening and speak.
            </div>
          )}
          {/* Full conversation text section */}
          {fullConversationText && (
            <div style={{ marginTop: 24, background: 'rgba(255,255,255,0.10)', padding: 16, borderRadius: 12 }}>
              <h3 style={{ color: '#38bdf8' }}>Full Conversation Text</h3>
              <pre style={{ whiteSpace: 'pre-wrap', color: '#e0e7ef', fontSize: 16 }}>{fullConversationText}</pre>
            </div>
          )}
        </div>

        {/* Conversation Help Section */}
        <div className="conversation-help-section" style={{ marginBottom: '2rem', padding: '2rem', background: 'rgba(255,255,255,0.08)', borderRadius: 16 }}>
          <h2 style={{ color: '#fbbf24', marginBottom: 12 }}>Conversation Help (Transcript & Gemini Response)</h2>
          <input
            type="file"
            accept="audio/*"
            onChange={handleConversationAudioUpload}
            disabled={convHelpLoading}
            style={{ marginBottom: 16 }}
          />
          {convHelpLoading && <div style={{ color: '#a5b4fc', marginBottom: 8 }}>Processing audio...</div>}
          {convHelpError && <div style={{ color: '#ef4444', marginBottom: 8 }}>{convHelpError}</div>}
          {conversationTranscript && (
            <div className="conversation-transcript" style={{ marginBottom: 16, background: 'rgba(255,255,255,0.10)', padding: 16, borderRadius: 12 }}>
              <h3 style={{ color: '#38bdf8' }}>Conversation Transcript</h3>
              <pre style={{ whiteSpace: 'pre-wrap', color: '#e0e7ef', fontSize: 16 }}>{conversationTranscript}</pre>
            </div>
          )}
          {geminiResponse && (
            <div className="gemini-response" style={{ background: 'rgba(34,197,94,0.10)', padding: 16, borderRadius: 12 }}>
              <h3 style={{ color: '#34d399' }}>Gemini's Response</h3>
              <pre style={{ whiteSpace: 'pre-wrap', color: '#d1fae5', fontSize: 16 }}>{geminiResponse}</pre>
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

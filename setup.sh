#!/bin/bash

# Real-Time Voice Support Assistant Setup Script
echo "🎤 Setting up Real-Time Voice Support Assistant..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
check_python() {
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | cut -d " " -f 2)
        print_success "Python $PYTHON_VERSION found"
        return 0
    else
        print_error "Python 3.10+ is required but not found"
        return 1
    fi
}

# Check if Node.js is installed
check_node() {
    if command -v node &> /dev/null; then
        NODE_VERSION=$(node --version)
        print_success "Node.js $NODE_VERSION found"
        return 0
    else
        print_error "Node.js 18+ is required but not found"
        return 1
    fi
}

# Setup backend
setup_backend() {
    print_status "Setting up backend..."
    cd backend
    
    # Create virtual environment
    print_status "Creating Python virtual environment..."
    python3 -m venv venv
    
    # Activate virtual environment
    source venv/bin/activate
    
    # Install dependencies
    print_status "Installing Python dependencies..."
    pip install -r requirements.txt
    
    # Create .env file if it doesn't exist
    if [ ! -f .env ]; then
        print_status "Creating .env file..."
        cp .env.example .env
        print_warning "Please edit backend/.env and add your OpenAI API key"
    fi
    
    cd ..
    print_success "Backend setup complete"
}

# Setup frontend
setup_frontend() {
    print_status "Setting up frontend..."
    cd frontend
    
    # Install dependencies
    print_status "Installing Node.js dependencies..."
    npm install
    
    cd ..
    print_success "Frontend setup complete"
}

# Setup Whisper.cpp (optional)
setup_whisper() {
    print_status "Setting up Whisper.cpp (optional)..."
    print_warning "This step is optional. If it fails, the app will use Web Speech API as fallback."
    
    read -p "Do you want to install Whisper.cpp for local transcription? (y/N): " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cd backend
        
        # Check if CUDA is available
        if command -v nvcc &> /dev/null; then
            print_status "CUDA detected, building with GPU support..."
            CUDA_FLAG="WHISPER_CUDA=1"
        else
            print_status "No CUDA detected, building CPU-only version..."
            CUDA_FLAG=""
        fi
        
        # Clone whisper.cpp
        if [ ! -d "whisper.cpp" ]; then
            print_status "Cloning whisper.cpp..."
            git clone https://github.com/ggerganov/whisper.cpp.git
        fi
        
        cd whisper.cpp
        
        # Build whisper.cpp
        print_status "Building whisper.cpp..."
        if make $CUDA_FLAG; then
            print_success "Whisper.cpp built successfully"
            
            # Download model
            print_status "Downloading base model..."
            if ./models/download-ggml-model.sh base; then
                print_success "Model downloaded successfully"
                
                # Copy binary
                cp main ../whisper-main
                print_success "Whisper.cpp setup complete"
            else
                print_warning "Model download failed, but you can download it manually later"
            fi
        else
            print_warning "Whisper.cpp build failed, will use Web Speech API fallback"
        fi
        
        cd ../..
    else
        print_status "Skipping Whisper.cpp setup - will use Web Speech API"
    fi
}

# Main setup function
main() {
    print_status "Starting setup process..."
    
    # Check prerequisites
    if ! check_python || ! check_node; then
        print_error "Prerequisites not met. Please install Python 3.10+ and Node.js 18+"
        exit 1
    fi
    
    # Setup components
    setup_backend
    setup_frontend
    setup_whisper
    
    print_success "🎉 Setup complete!"
    echo
    print_status "Next steps:"
    echo "1. Edit backend/.env and add your OpenAI API key"
    echo "2. Start the backend: cd backend && source venv/bin/activate && uvicorn main:app --reload"
    echo "3. Start the frontend: cd frontend && npm run dev"
    echo "4. Open http://localhost:5173 in your browser"
    echo
    print_warning "Note: If Whisper.cpp setup failed, the app will automatically use Web Speech API"
}

# Run main function
main
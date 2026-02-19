#!/bin/bash

# ═══════════════════════════════════════════════════════════════════════════════
# EDEN REALISM ENGINE - Autonomous Diffusion Studio Launcher
# One-command startup with intelligent environment detection
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo ""
echo -e "${PURPLE}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${PURPLE}║${NC}                                                              ${PURPLE}║${NC}"
echo -e "${PURPLE}║${NC}  🎬 ${CYAN}EDEN REALISM ENGINE${NC} - ${PURPLE}Autonomous Diffusion Studio${NC}            ${PURPLE}║${NC}"
echo -e "${PURPLE}║${NC}                                                              ${PURPLE}║${NC}"
echo -e "${PURPLE}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# ═══════════════════════════════════════════════════════════════════════════════
# Environment Configuration
# ═══════════════════════════════════════════════════════════════════════════════

# Set environment variables
export SEAGATE_PATH="${SEAGATE_PATH:-/mnt/seagate/models}"
export COMFYUI_URL="${COMFYUI_URL:-http://127.0.0.1:8188}"
export DB_PATH="${DB_PATH:-./eden_realism.db}"

# Load API keys from .env if exists
if [ -f ".env" ]; then
    echo -e "${BLUE}📄 Loading environment from .env...${NC}"
    set -a
    source .env
    set +a
fi

# ═══════════════════════════════════════════════════════════════════════════════
# System Checks
# ═══════════════════════════════════════════════════════════════════════════════

echo -e "${BLUE}🔍 Performing system checks...${NC}"
echo ""

# Check Python version
PYTHON_CMD=""
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
    echo -e "  ${GREEN}✓${NC} Python 3 detected: $PYTHON_VERSION"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
    echo -e "  ${GREEN}✓${NC} Python detected: $PYTHON_VERSION"
else
    echo -e "  ${RED}✗${NC} Python not found. Please install Python 3.8+"
    exit 1
fi

# Check if ComfyUI is running
echo -e "  ${BLUE}→${NC} Checking ComfyUI at $COMFYUI_URL..."
if curl -s "$COMFYUI_URL/system_stats" > /dev/null 2>&1; then
    echo -e "  ${GREEN}✓${NC} ComfyUI is running"
    COMFYUI_AVAILABLE=true
else
    echo -e "  ${YELLOW}⚠${NC} ComfyUI not detected at $COMFYUI_URL"
    echo -e "      ${YELLOW}Note:${NC} EDEN REALISM ENGINE will start but generation requires ComfyUI."
    echo -e "      Start ComfyUI with: ${CYAN}python main.py --listen${NC}"
    COMFYUI_AVAILABLE=false
fi

# Check Seagate path
echo -e "  ${BLUE}→${NC} Checking model library at $SEAGATE_PATH..."
if [ -d "$SEAGATE_PATH" ]; then
    MODEL_COUNT=$(find "$SEAGATE_PATH" -type f \( -name "*.safetensors" -o -name "*.ckpt" \) 2>/dev/null | wc -l)
    echo -e "  ${GREEN}✓${NC} Model library accessible ($MODEL_COUNT models found)"
else
    echo -e "  ${YELLOW}⚠${NC} Model path not found: $SEAGATE_PATH"
    echo -e "      ${YELLOW}Note:${NC} Creating fallback structure for testing."
    mkdir -p "$SEAGATE_PATH"/checkpoints "$SEAGATE_PATH"/Lora "$SEAGATE_PATH"/ControlNet "$SEAGATE_PATH"/VAE
fi

echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# Virtual Environment Setup
# ═══════════════════════════════════════════════════════════════════════════════

if [ ! -d "venv" ]; then
    echo -e "${BLUE}📦 Creating virtual environment...${NC}"
    $PYTHON_CMD -m venv venv
    echo -e "${GREEN}✓${NC} Virtual environment created"
fi

echo -e "${BLUE}📦 Activating virtual environment...${NC}"
source venv/bin/activate

# Upgrade pip
echo -e "${BLUE}📦 Upgrading pip...${NC}"
pip install --upgrade pip -q

# Install dependencies
echo -e "${BLUE}📦 Installing dependencies...${NC}"
pip install -r requirements.txt -q
echo -e "${GREEN}✓${NC} Dependencies installed"

echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# Port Detection
# ═══════════════════════════════════════════════════════════════════════════════

echo -e "${BLUE}🔌 Detecting available port...${NC}"

# Python script to find available port
AVAILABLE_PORT=$(python3 -c "
import socket
from contextlib import closing

def find_available_port(start_port=8000, max_port=9000):
    for port in range(start_port, max_port):
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            sock.settimeout(1)
            if sock.connect_ex(('127.0.0.1', port)) != 0:
                return port
    return None

port = find_available_port()
print(port if port else '8000')
")

echo -e "${GREEN}✓${NC} Using port: ${CYAN}$AVAILABLE_PORT${NC}"
echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# Startup
# ═══════════════════════════════════════════════════════════════════════════════

echo -e "${BLUE}🚀 Starting EDEN REALISM ENGINE API...${NC}"
echo ""

# Create startup script with detected port
cat > .startup.py << 'EOF'
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run main
from main import app, find_available_port
import uvicorn

if __name__ == "__main__":
    port = find_available_port()
    print(f"\n🎬 EDEN REALISM ENGINE API starting on http://0.0.0.0:{port}")
    print(f"   Frontend: http://localhost:{port}/")
    print(f"   API Docs: http://localhost:{port}/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
EOF

# Start the server in background
echo -e "${CYAN}Starting server...${NC}"
python3 .startup.py &
SERVER_PID=$!

# Wait for server to be ready
echo -e "${BLUE}⏳ Waiting for server to start...${NC}"
MAX_ATTEMPTS=30
ATTEMPT=0
while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    if curl -s "http://localhost:$AVAILABLE_PORT/api/status" > /dev/null 2>&1; then
        echo -e "${GREEN}✓${NC} Server is ready!"
        break
    fi
    ATTEMPT=$((ATTEMPT + 1))
    sleep 0.5
done

if [ $ATTEMPT -eq $MAX_ATTEMPTS ]; then
    echo -e "${RED}✗${NC} Server failed to start within timeout"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# Launch Browser
# ═══════════════════════════════════════════════════════════════════════════════

echo -e "${BLUE}🌐 Opening browser...${NC}"

# Try to open browser
if command -v xdg-open &> /dev/null; then
    xdg-open "http://localhost:$AVAILABLE_PORT/" > /dev/null 2>&1 &
    echo -e "${GREEN}✓${NC} Opened in default browser"
elif command -v open &> /dev/null; then
    open "http://localhost:$AVAILABLE_PORT/" > /dev/null 2>&1 &
    echo -e "${GREEN}✓${NC} Opened in default browser"
elif command -v start &> /dev/null; then
    start "http://localhost:$AVAILABLE_PORT/" > /dev/null 2>&1 &
    echo -e "${GREEN}✓${NC} Opened in default browser"
else
    echo -e "${YELLOW}⚠${NC} Could not auto-open browser"
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════════════════

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║${NC}  🎉 ${PURPLE}EDEN REALISM ENGINE is running!${NC}                                  ${GREEN}║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "  ${CYAN}Frontend:${NC}  http://localhost:${AVAILABLE_PORT}/"
echo -e "  ${CYAN}API Docs:${NC}  http://localhost:${AVAILABLE_PORT}/docs"
echo -e "  ${CYAN}Status:${NC}    http://localhost:${AVAILABLE_PORT}/api/status"
echo ""
echo -e "  ${PURPLE}Features:${NC}"
echo -e "    • Natural language to image generation"
echo -e "    • Auto-selects models from 5TB library"
echo -e "    • Cinematic controls (lens, lighting, film stock)"
echo -e "    • Real-time WebSocket progress"
echo -e "    • Gallery with generation history"
echo ""

if [ "$COMFYUI_AVAILABLE" = false ]; then
    echo -e "  ${YELLOW}⚠ Note:${NC} ComfyUI not detected. Install and start it for generation:"
    echo -e "          ${CYAN}https://github.com/comfyanonymous/ComfyUI${NC}"
    echo ""
fi

echo -e "  ${YELLOW}Press Ctrl+C to stop the server${NC}"
echo ""

# Wait for server process
wait $SERVER_PID

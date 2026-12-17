#!/bin/bash
# Development startup script for Smart Attendance System

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "🚀 Starting Smart Attendance System in development mode..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Use venv python directly (works in scripts)
VENV_PYTHON="$PROJECT_ROOT/venv/bin/python"

# Ensure pip is installed in venv
if [ ! -f "$PROJECT_ROOT/venv/bin/pip" ] && [ ! -f "$PROJECT_ROOT/venv/bin/pip3" ]; then
    echo "📦 Installing pip in virtual environment..."
    "$VENV_PYTHON" -m ensurepip --upgrade
fi

# Use pip3 or python -m pip
VENV_PIP="$PROJECT_ROOT/venv/bin/pip3"

# Install/update dependencies
echo "📦 Installing dependencies..."
"$VENV_PYTHON" -m pip install --upgrade pip
"$VENV_PYTHON" -m pip install -r requirements.txt

# Initialize database
echo "🗄️  Initializing database..."
"$VENV_PYTHON" scripts/init_db.py

# Enroll persons from data directory
echo "👥 Enrolling persons..."
"$VENV_PYTHON" scripts/enroll_from_data.py --model vggface2

# Function to cleanup on exit
cleanup() {
    echo "🛑 Shutting down..."
    kill $(jobs -p) 2>/dev/null
    exit 0
}
trap cleanup SIGINT SIGTERM

# Start backend API
echo "🔧 Starting backend API on http://localhost:8000"
DATABASE_URL=sqlite:///data/attendance.db "$VENV_PYTHON" scripts/run_api.py &
BACKEND_PID=$!

# Wait for backend to be ready
sleep 3

# Start frontend
echo "🎨 Starting frontend on http://localhost:3000"
cd "$PROJECT_ROOT/web"
npm install
npm run dev &
FRONTEND_PID=$!

echo ""
echo "✅ Smart Attendance System is running!"
echo "   Backend API:  http://localhost:8000"
echo "   Frontend:     http://localhost:3000"
echo "   API Docs:     http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"

# Wait for processes
wait $BACKEND_PID $FRONTEND_PID
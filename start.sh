#!/usr/bin/env bash
# start.sh — launch the vectorless RAG server
set -e

cd "$(dirname "$0")"

# Install deps if needed
if ! python -c "import fastapi" 2>/dev/null; then
  pip install -r backend/requirements.txt -q
fi

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null; then
  echo "⚠️  Ollama is not running. Please start Ollama first."
  exit 1
fi

# Ensure model is pulled
MODEL="deepseek-r1:1.5b"
echo "Checking model $MODEL..."
ollama pull $MODEL

# 4. Launch Backend
echo "🚀 Starting server at http://127.0.0.1:8000"
cd backend
python3 -m uvicorn main:app --host 127.0.0.1 --port 8000




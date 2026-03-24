#!/usr/bin/env bash

PID_FILE="/tmp/comfyui.pid"
if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        echo "Stopping ComfyUI (PID: $PID)..."
        kill "$PID"
        rm "$PID_FILE"
        echo "Stopped."
    else
        echo "ComfyUI process $PID not running."
        rm "$PID_FILE"
    fi
else
    echo "No PID file found. Trying to find ComfyUI process..."
    pkill -f "ComfyUI/main.py" 2>/dev/null && echo "Stopped." || echo "Not running."
fi

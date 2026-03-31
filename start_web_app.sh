#!/bin/bash

# Recipe Optimizer Web App Startup Script

echo "🍳 Starting Recipe Optimization Web App..."
echo ""

# Check if reflex is installed
if ! python -c "import reflex" 2>/dev/null; then
    echo "❌ Reflex is not installed!"
    echo "Installing Reflex..."
    pip install reflex
    echo ""
fi

# Initialize reflex if needed
if [ ! -d ".web" ]; then
    echo "📦 Initializing Reflex app..."
    reflex init
    echo ""
fi

# Run the app
echo "🚀 Starting the web server..."
echo "Open your browser to: http://localhost:3000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

reflex run

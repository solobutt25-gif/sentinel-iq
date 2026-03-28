#!/bin/bash
echo "[SENTINEL IQ] Installing..."
SHARE="$HOME/.local/share/sentineliq"
BIN="$HOME/.local/bin"
mkdir -p "$SHARE/models" "$SHARE/logs" "$SHARE/faces" "$BIN" "$HOME/.local/share/applications"

cp sentineliq.py "$HOME/sentineliq.py"

# Copy available models
[ -f models/yolo11m-seg.pt ] && cp models/yolo11m-seg.pt "$SHARE/models/"
[ -f models/yolo26s-seg.pt ] && cp models/yolo26s-seg.pt "$SHARE/models/"
[ -f models/yolo11n.pt ] && cp models/yolo11n.pt "$SHARE/models/"

# Copy faces directory if it has enrolled faces
if [ -d faces ] && [ "$(ls -A faces 2>/dev/null)" ]; then
    cp -r faces/* "$SHARE/faces/" 2>/dev/null
fi

# Copy icon
[ -f icon.png ] && cp icon.png "$SHARE/"

# Detect python — prefer venv, fall back to system
if [ -f "$HOME/.venv/bin/activate" ]; then
    PYTHON_CMD="source \"$HOME/.venv/bin/activate\" && exec python3"
    ACTIVATE="source \"$HOME/.venv/bin/activate\""
elif [ -f "$HOME/people_counter_app/venv/bin/activate" ]; then
    PYTHON_CMD="source \"$HOME/people_counter_app/venv/bin/activate\" && exec python3"
    ACTIVATE="source \"$HOME/people_counter_app/venv/bin/activate\""
else
    PYTHON_CMD="exec python3"
    ACTIVATE=""
fi

cat > "$BIN/sentineliq" << LAUNCHER
#!/bin/bash
export DISPLAY="\${DISPLAY:-:1}"
export MODEL_PATH="\$HOME/.local/share/sentineliq/models/yolo26s-seg.pt"
export FACES_DIR="\$HOME/.local/share/sentineliq/faces"
$ACTIVATE
exec python3 "\$HOME/sentineliq.py" "\$@"
LAUNCHER
chmod +x "$BIN/sentineliq"
cp "$BIN/sentineliq" "$BIN/people_counter"

cat > "$HOME/.local/share/applications/sentineliq.desktop" << DESK
[Desktop Entry]
Version=2.0
Type=Application
Name=SENTINEL IQ
Comment=AI-powered footfall analytics with facial recognition
Exec=$BIN/sentineliq
Icon=$SHARE/icon.png
Terminal=false
Categories=Utility;Video;
DESK

update-desktop-database "$HOME/.local/share/applications/" 2>/dev/null
echo "[SENTINEL IQ] Installed!"
echo "  Launcher: $BIN/sentineliq"
echo "  Faces:    $SHARE/faces/"
echo "  Models:   $SHARE/models/"
echo ""
echo "  Keys: Q=quit | R=reset | E=enroll face"
echo "  Enroll: press E or click ENROLL FACE button"

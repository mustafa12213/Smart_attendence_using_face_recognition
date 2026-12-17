#!/usr/bin/env python
"""
Desktop Smart Attendance - face recognition (no website).

Opens the camera in an OpenCV window, recognizes faces and records attendance.

Examples:
    python scripts/run_desktop_attendance.py
    python scripts/run_desktop_attendance.py --image data/some_photo.jpg
    python scripts/run_desktop_attendance.py --model buffalo_l --device cpu --threshold 0.6
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attendance.desktop_app import main

if __name__ == "__main__":
    sys.exit(main())

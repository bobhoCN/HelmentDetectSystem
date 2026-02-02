# Construction Safety Management System

A real-time safety monitoring system for construction sites based on the CanMV K230 development board.

## Overview

This system integrates three core functions:

- **Face Detection & Recognition**: Detects faces using AI models and matches them against a registered database
- **Helmet Detection**: Identifies whether workers are wearing safety helmets using YOLOv8
- **Face Registration**: Captures photos and extracts facial features for database registration

## Key Features

| Feature | Description |
|---------|-------------|
| Dual-mode Operation | Left screen: Camera mode for photo capture. Right screen: Face registration mode |
| Real-time Detection | Processes video stream at 30+ FPS with on-device AI inference |
| Touch Interaction | 9-grid touch interface for easy navigation |
| Visual Feedback | Color-coded status display (Green: helmet, Red: no helmet, Yellow: unknown) |
| Time Tracking | Records helmet wearing duration for each worker |

## Hardware Requirements

- CanMV K230 development board
- LCD screen (800x480)
- Camera sensor
- Touch panel

## Software Architecture

```
┌────────────────────────────────────────┐
│          combined_app.py               │
├────────────────────────────────────────┤
│  Main Loop: Detection + Display        │
├──────────────┬─────────────────────────┤
│ FaceDetectApp │ YOLOv8 (Helmet)        │
│ FaceRegApp   │                        │
└──────────────┴─────────────────────────┘
```

## Data Storage

- **Facial Features**: `/sdcard/examples/utils/db/*.bin` (128-dimensional float vectors)
- **Registered Photos**: `/sdcard/examples/utils/db_img/*.jpg`

## AI Models

| Model | Input Size | Function |
|-------|------------|----------|
| face_detection_320.kmodel | 320x320 | Face detection + 5-point landmarks |
| face_recognition.kmodel | 112x112 | 128-dim feature extraction |
| best.kmodel | 320x320 | Helmet classification |

## Future Extensions

The system supports WiFi connectivity for server integration:
- Upload registration photos to server
- Report helmet violations in real-time
- Centralized monitoring via web interface

## Quick Start

1. Upload `combined_app.py` to the K230 board
2. Ensure AI models are in `/sdcard/examples/kmodel/`
3. Run the script

## Documentation

- [combined_app Design Document](docs/combined_app%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3.md)
- [Server Development Plan](docs/%E6%9C%8D%E5%8A%A1%E5%99%A8%E5%8A%9F%E8%83%BD%E5%BC%80%E5%8F%91%E9%A1%B9%E5%88%92.md)

## License

For educational and development purposes.

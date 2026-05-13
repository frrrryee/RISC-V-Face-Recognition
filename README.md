# RISC-V Face Recognition System

A lightweight face recognition system built with OpenCV, designed for deployment on RISC-V embedded platforms.

## Features

- Multi-angle face data collection (frontal + profile faces)
- Automated quality filtering for collected samples
- Data augmentation (horizontal flip, brightness adjustment)
- LBPH-based face recognition model training
- Real-time face recognition via USB camera

## Project Structure

```
RISC-V-Face-Recognition/
├── face_recognition.py              # Main program (collection, training, recognition)
├── haarcascade_frontalface_default.xml  # Frontal face detector
├── haarcascade_profileface.xml      # Profile face detector
├── requirements.txt                 # Python dependencies
├── .gitignore
└── faces_dataset/                   # Face data (not included in repo)
    └── <person_name>/
        ├── frontal_*.jpg
        └── left_*.jpg
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Collect face data

```bash
python face_recognition.py
# Select option 1: Collect frontal face data
# Select option 2: Collect profile face data
```

### 3. Train model

```bash
python face_recognition.py
# Select option 3: Train model
```

### 4. Real-time recognition

```bash
python face_recognition.py
# Select option 4: Real-time recognition
```

## Technical Details

- **Face Detection**: Haar Cascade classifiers (frontal + profile)
- **Recognition Algorithm**: LBPH (Local Binary Patterns Histograms)
- **Image Size**: 200x200 grayscale
- **Data Augmentation**: Horizontal flip + brightness scaling (alpha 0.8/1.2)
- **Quality Control**: Position-based frontal face filtering + aspect ratio check
- **Camera Index**: Default `4` (adjust in code for your device)

## Notes

- This system uses traditional computer vision methods (not deep learning), optimized for resource-constrained RISC-V platforms.
- The `faces_dataset/` directory and `face_model.yml` are excluded from the repository. You need to collect your own training data.
- Haar Cascade XML files are from the OpenCV distribution.

## Requirements

- Python 3.8+
- OpenCV 4.x (with `cv2.face` module)
- NumPy

## License

MIT License

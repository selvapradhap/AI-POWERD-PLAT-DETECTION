# AI-Powered Plant Security & Health Guardian

An AI-powered web application for plant disease detection and health monitoring using deep learning (TensorFlow/Keras) and object detection (YOLOv8).

## Features

- 🌱 **Plant Disease Detection**: Classify plant health status (Healthy, Leaf Spot, Pest, Dry Soil, Sunlight Stress)
- 🔒 **Intrusion Detection**: Monitor plants using YOLOv8 for security
- 📸 **Image Upload**: Easy-to-use web interface for analyzing plant images
- 📊 **Real-time Results**: Get instant health results and recommendations
- 🌐 **RESTful API**: Backend API for integration with other applications

## Tech Stack

- **Frontend**: HTML, CSS, JavaScript
- **Backend**: Flask, Flask-CORS
- **ML/AI**: TensorFlow, Keras, YOLOv8 (Ultralytics)
- **Image Processing**: Pillow (PIL)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/selvapradhap/AI-POWERD-PLAT-DETECTION.git
cd AI-POWERD-PLAT-DETECTION
```

2. Create and activate virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python plant.py
```

5. Open your browser and go to `http://localhost:5000`

## Usage

1. Upload a plant image
2. Click "Analyze Plant" button
3. View health status, suggestions, and predictions
4. Use the intrusion detection feature for security monitoring

## Model Files

- `plant_model.h5` - Pre-trained plant disease classifier
- `yolov8n.pt` - YOLOv8 nano model (optional, for intrusion detection)

## Deployment

This application can be deployed to:
- Heroku
- PythonAnywhere
- AWS (EC2, Lambda)
- Google Cloud Platform
- Azure App Service

See deployment guides in the docs/ folder.

## Environment Variables

- `PLANT_MODEL_PATH` - Path to plant classifier model (default: models/plant_classifier.h5)
- `YOLO_WEIGHTS_PATH` - Path to YOLO weights (default: models/yolov8n.pt)
- `PLANT_LABELS` - Comma-separated plant disease labels

## License

MIT License

## Author

Selva Pradhap

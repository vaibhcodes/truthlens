# TruthLens

An AI-powered multimodal platform for analysing text, images, and videos for potential misinformation and deepfake manipulation using NLP, ResNet-18, and OpenCV.

## Project Structure

```text
TruthLens/
├── datasets/
│   ├── faceforensics/       # FaceForensics++ / deepfake image & video data
│   └── liar/                # LIAR dataset for fake news / text classification
├── models/                  # Saved model checkpoints (.pth, .pkl)
├── preprocessing/           # Frame extraction, face detection, and text cleaning
├── training/                # Model training and evaluation scripts
├── detection/               # Inference modules for image, video, and text
├── utils/                   # Shared video and prediction helpers
├── config.py                # Centralized paths, hyperparameters, and device config
├── app.py                   # Streamlit web application
└── requirements.txt         # Python dependencies
```

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Training

Run the training and evaluation scripts from the project root:

```bash
# Train the ResNet-18 visual deepfake detector
python -m training.train_resnet18

# Train the NLP misinformation classifier
python -m training.train_text_model

# Evaluate trained models
python -m training.evaluate_models
```

## Running the App

Launch the Streamlit interface:

```bash
streamlit run app.py
```

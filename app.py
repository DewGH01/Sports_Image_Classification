# app.py
from flask import Flask, request, render_template, jsonify
import os
from PIL import Image
import io
import base64

import torch
from transformers import ViTForImageClassification, ViTImageProcessor


app = Flask(__name__)


MODEL_DIR = os.path.join(os.path.dirname(__file__), 'static', 'models')

LABELS = ['AmericanFootball', 'Basketball', 'Soccer', 'Tennis', 'Volleyball']
ID_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

# --- Load the pre-trained model and processor ---
try:
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    
    
    model = ViTForImageClassification.from_pretrained(MODEL_DIR)
    
    model.eval() # Set the model to evaluation mode for inference
    print("Model and processor loaded successfully!")
except Exception as e:
    print(f"Error loading model or processor: {e}")
    print(f"Please ensure 'config.json' and 'model.safetensors' are in {MODEL_DIR}")
    print("Also ensure you have an internet connection for the initial download of the processor if not cached.")
    
    processor = None
    model = None

@app.route('/')
def home():
    """Renders the homepage (home.html)."""
    return render_template('home.html')

@app.route('/classify')
def classify_page():
    """Renders the image classification page (index.html)."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload, runs prediction, and returns the result."""
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No selected image file'}), 400

    if file:
        try:
            
            img_bytes = file.read()
            
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            
            if processor is None or model is None:
                return jsonify({'error': 'Model or processor failed to load at startup. Check server logs.'}), 500

            
            inputs = processor(images=image, return_tensors="pt")

            
            with torch.no_grad(): 
                outputs = model(**inputs)
            
            
            logits = outputs.logits
            predicted_class_id = logits.argmax(-1).item()

            
            predicted_label = ID_TO_LABEL.get(predicted_class_id, "Unknown") 

            
            return jsonify({'prediction': predicted_label})

        except Exception as e:
            
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    
    app.run(debug=True)

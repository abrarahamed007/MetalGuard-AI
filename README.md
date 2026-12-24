# MetalGuard AI – Steel Surface Defect Classification

## Overview
MetalGuard AI is a deep learning-based steel surface defect classification system that uses Convolutional Neural Networks (CNN) and TensorFlow to identify defects in steel surface images.

The application allows users to upload steel images and receive an AI-based prediction with confidence scores for each defect category.

## Defect Categories
The model classifies steel surface images into six categories:

- Crazing
- Inclusion
- Patches
- Pitted Surface
- Rolled-in Scale
- Scratches

## Technologies Used
- Python
- TensorFlow / Keras
- CNN (Convolutional Neural Network)
- NumPy
- Pandas
- Streamlit
- Matplotlib
- Scikit-learn

## Project Features
- Steel surface defect classification
- Image upload and prediction
- Confidence scores for each defect category
- Analytics dashboard
- Prediction history
- Visual representation of model results

## Model Architecture
The CNN model processes input images resized to 128 × 128 pixels and predicts one of six defect categories using a Softmax output layer.

## Dataset
The project uses the NEU steel surface defect dataset, containing training and validation images across six defect categories.

The dataset is not included in this repository.

## How to Run

1. Clone this repository.
2. Install the required dependencies.
3. Download and place the dataset in the appropriate project folder if required by the application.
4. Run the Streamlit application:

```bash
python -m streamlit run app_latver.py
```

## Project Status
Developed as an academic machine learning project.

## Author
Abrar Ahamed

## Application Screenshots

### Dashboard
![Dashboard](Screenshots/Dashboard1.png.png)

### Defect Detection
![Defect Detection](Screenshots/DefectDetection1.png.png)

### Analytics
![Analytics](Screenshots/Analytics1.png.png)

### About Model
![About Model](Screenshots/AboutModel1.png.png)
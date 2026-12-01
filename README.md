# Human Disease Classification Using Customized CNN

## Project Overview
This project develops a customized Convolutional Neural Network (CNN) to classify chest X-ray images into two categories: Normal and Pneumonia.

## Model Architecture
- Input: 128 × 128 grayscale images
- Three convolutional blocks: 32, 64 and 128 filters
- ReLU activation and max pooling
- Dropout: 0.5
- Dense layer: 128 neurons
- Sigmoid output layer

## Dataset
Balanced subset of the Chest X-ray Pneumonia dataset.

- Training images: 209
- Validation images: 44
- Test images: 47

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 87.23% |
| Precision | 88.89% |
| Recall | 80.00% |
| Specificity | 92.59% |
| F1-score | 84.21% |
| Training time | 48.5 seconds |
| Model size | 37.86 MB |
| Inference time | 91.40 ms/image |

## Project Files
- Customized_CNN_Pneumonia_Classification.ipynb – implementation and evaluation
- app.py – Gradio application
- confusion_matrix.png – test results
- training_curves.png – training performance
- results_summary.csv – evaluation metrics

## Technologies
Python, TensorFlow, Keras, NumPy, Matplotlib, Scikit-learn and Gradio.

## Disclaimer
This project is for academic research and educational purposes only. It is not clinically validated and must not be used for medical diagnosis.

# Real-Time SIBI & BISINDO Sign Language Recognition

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

Official source code repository for the research paper: **"Real-Time Recognition of SIBI and BISINDO Sign Language using MediaPipe and Dual-Head CNN-LSTM"**.

## 📌 Overview
This project presents a simultaneous real-time translation system for Indonesian Sign Language (SIBI and BISINDO) and numbers. By utilizing MediaPipe for hand landmark extraction and a Dual-Head CNN-LSTM architecture, the system can classify 107 distinct sign classes while simultaneously identifying the language category. 

Key features include:
- **Global Anchor Normalization:** Preserves the spatial relationship between two hands.
- **CLAHE:** Enhances image contrast for better real-time performance in varying lighting conditions.
- **Dual-Head Architecture:** Simultaneously predicts the sign language (SIBI/BISINDO) and the specific gesture.

## 📂 Repository Structure
- `training_model.ipynb`: Jupyter Notebook used for data preprocessing, model training, and evaluation.
- `realtime_inference.py`: Python script for real-time webcam testing.
- `sibi_bisindo_dual_head_best.keras`: The trained model weights.
- `sign_meta.json`: Metadata containing the mapping of 107 class labels.
- `hand_landmarker.task`: MediaPipe model for hand landmark detection.

## 🛠️ Requirements & Installation
Ensure you have Python 3.10+ installed. Install the required dependencies:
```bash
pip install -r requirements.txt

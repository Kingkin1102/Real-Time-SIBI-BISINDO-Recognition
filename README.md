# Real-Time SIBI & BISINDO Sign Language Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.13-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📖 Overview
This repository contains the official source code and trained models for the research paper: **"Real-Time Recognition of SIBI and BISINDO Sign Language using MediaPipe and Dual-Head CNN-LSTM"**.

The project presents a simultaneous real-time translation system for Indonesian Sign Language (*Sistem Isyarat Bahasa Indonesia* / SIBI and *Bahasa Isyarat Indonesia* / BISINDO) and numerical gestures. By utilizing MediaPipe for hand landmark extraction and a novel Dual-Head CNN-LSTM architecture, the system can classify 107 distinct sign classes while simultaneously identifying the language category.

### 🌟 Key Features
- **Global Anchor Normalization:** Preserves the absolute physical space and spatial relationship between the two hands, improving robustness against hand rotations.
- **Dual-Head Architecture:** Simultaneously predicts the sign language (SIBI/BISINDO) and the specific gesture (107 classes).
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Integrated into the real-time webcam pipeline to maintain high performance in varying lighting conditions.
- **Optimized Training:** Utilizes Mixed Precision (float16) to reduce VRAM usage and enable larger batch sizes during training.

## 📂 Repository Structure
- `training_model.ipynb`: Jupyter Notebook containing the full pipeline for data acquisition, landmark extraction, model training, and evaluation (Confusion Matrix, F1-Score).
- `realtime_inference.py`: Python script for real-time webcam inference.
- `sibi_bisindo_dual_head_best.keras`: The final trained Dual-Head CNN-LSTM model weights.
- `sign_meta.json`: Metadata file containing the mapping of 107 class labels and language categories.
- `hand_landmarker.task`: MediaPipe model for hand landmark detection.
- `requirements.txt`: List of required Python dependencies.

## 📊 Dataset Information
The models were trained using a combination of publicly available datasets:
1. **SIBI Dataset:** Labeled Official Indonesian Sign Language (SIBI) Alphabet [Mendeley Data] (DOI: 10.17632/yhsgmynccf.1).
2. **BISINDO Dataset:** Indonesian Sign Language - BISINDO [Kaggle] (https://www.kaggle.com/datasets/agungmrf/indonesian-sign-language-bisindo).

## ⚙️ Installation & Requirements
Ensure you have **Python 3.10+** installed on your system. 

1. Clone this repository:
   ```bash
   git clone https://github.com/[GANTI_DENGAN_USERNAME_GITHUB_ANDA]/Real-Time-SIBI-BISINDO-Recognition.git
   cd Real-Time-SIBI-BISINDO-Recognition

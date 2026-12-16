# Breast Cancer Diagnostic Predictor — Final AI & ML Capstone Project

An end-to-end Machine Learning classification pipeline built as the capstone project for the **Codomax Digital Solutions AI & Python Internship**.

## Project Overview
This project analyzes tumor biopsy measurements from the Wisconsin Breast Cancer Diagnostic dataset to classify tumors as **Malignant** or **Benign**. It automates exploratory data analysis, feature scaling, multi-model benchmarking, and interactive sample inference.

## Key Features
- **Exploratory Data Analysis:** Automated inspection of dataset dimensions, class balance, and missing values using `pandas` and `numpy`.
- **Multi-Model Benchmarking:** Trains and compares **Logistic Regression** (with `StandardScaler`) and **Random Forest Classifier** using stratified train-test splits.
- **Comprehensive Evaluation:** Outputs accuracy, precision, recall, F1-score, and confusion matrices via `scikit-learn`.
- **Interactive Inference CLI:** Allows testing individual unseen samples with model confidence scores.

## Tech Stack
- **Language:** Python 3
- **Libraries:** NumPy, Pandas, Scikit-learn

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

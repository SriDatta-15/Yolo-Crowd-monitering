# YOLOv8 Real-Time CCTV Surveillance & Crowd Monitoring System

An automated alerting system driven by person detection and crowd density anomaly monitoring to support crime prevention and public safety.

## Overview

This project processes video or CCTV feeds in real time to detect people, analyze crowd density, identify density anomalies, and trigger automated alerts through an interactive Streamlit interface.

## Tech Stack

- **Language:** Python
- **Computer Vision & AI:** YOLOv8, OpenCV, Machine Learning, Deep Learning
- **Interface / Dashboard:** Streamlit

## Key Features

- **Real-Time Person Detection:** Detects individuals across live or recorded video streams using YOLOv8.
- **Crowd Density & Anomaly Monitoring:** Tracks crowd levels and flags unusual density spikes or anomalies.
- **Automated Alert Generation:** Triggers alerts when density thresholds or safety anomalies occur.
- **Interactive Dashboard:** Built with Streamlit for monitoring feeds and viewing alert status.

## Setup & Run Commands

Run the following commands in order (adjusting repository URL, folder name, entry file, and environment variables as needed):

```bash
git clone <your-repository-url>
cd <your-project-folder>
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install ultralytics opencv-python streamlit numpy pandas
streamlit run app.py

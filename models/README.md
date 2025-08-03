# Models Folder

This directory is used to store evaluation results and model outputs when running the evaluation scripts.

## Purpose

When you run `src/use_pretrained_model.py` or `src/evaluate.py`, the evaluation results (CSV files with metrics) 
will be saved in this directory.

## Why is it empty?

The folder is initially empty because:

1. We use pre-trained YOLOv8 models (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt) that are stored in the root directory
2. These models are downloaded automatically when needed if not present
3. No custom training was performed as the pre-trained COCO models perform excellently for office object detection

If you run the evaluation scripts, this folder will be populated with result files.

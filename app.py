import streamlit as st
import os
import sys
import shutil

# Set path to use dashboard module
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard'))

# Import main function from dashboard module
try:
    from dashboard.improved_app import main
    print("Using improved dashboard with YOLOv8 COCO models")
except ImportError:
    print("ERROR: Could not load dashboard module")
    sys.exit(1)

if __name__ == "__main__":
    # Make sure YOLOv8 is downloaded
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")  # This will download if not present
        print("YOLOv8 model loaded successfully")
    except Exception as e:
        print(f"Note: YOLOv8 model may need to be downloaded: {e}")
    
    # Run the app
    main()

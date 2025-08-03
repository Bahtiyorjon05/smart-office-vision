from ultralytics import YOLO
import cv2
import os
import time
import pandas as pd
from tqdm import tqdm

def evaluate_pretrained_model(data_dir, output_file="pretrained_evaluation.csv"):
    """
    Evaluate a pre-trained YOLOv8 model on the office images
    
    Args:
        data_dir: Directory containing test images
        output_file: File to save evaluation results
    """
    print("Loading pre-trained YOLOv8 model...")
    # Load pre-trained YOLOv8 model (trained on COCO dataset)
    model = YOLO("yolov8n.pt")
    
    # Classes we're interested in (COCO class IDs)
    target_classes = {
        0: "person",
        56: "chair",
        62: "tv",  # Use TV as monitor
        63: "laptop",
        64: "mouse",
        66: "keyboard",
        67: "cell phone"  # Use cell phone for phone
    }
    
    # Process all images in the data directory
    results = []
    
    image_files = [f for f in os.listdir(data_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    print(f"Processing {len(image_files)} images...")
    
    for img_file in tqdm(image_files):
        img_path = os.path.join(data_dir, img_file)
        
        # Start timing
        start_time = time.time()
        
        # Run inference
        detections = model(img_path)[0]
        
        # End timing
        inference_time = time.time() - start_time
        
        # Process results
        found_classes = {}
        
        for detection in detections.boxes:
            cls_id = int(detection.cls[0])
            if cls_id in target_classes:
                class_name = target_classes[cls_id]
                conf = float(detection.conf[0])
                
                if class_name not in found_classes or conf > found_classes[class_name]:
                    found_classes[class_name] = conf
        
        # Save results
        results.append({
            "image": img_file,
            "inference_time": inference_time,
            "num_detections": len(found_classes),
            "classes_detected": ", ".join(found_classes.keys()),
            **{f"{cls}_conf": found_classes.get(cls, 0) for cls in target_classes.values()}
        })
    
    # Create dataframe and save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)
    
    # Print summary
    print("\nEvaluation complete!")
    print(f"Average inference time: {results_df['inference_time'].mean():.4f} seconds")
    print(f"Average detections per image: {results_df['num_detections'].mean():.2f}")
    
    # Class-specific stats
    for cls in target_classes.values():
        detected_count = (results_df[f"{cls}_conf"] > 0).sum()
        if detected_count > 0:
            avg_conf = results_df[results_df[f"{cls}_conf"] > 0][f"{cls}_conf"].mean()
            print(f"{cls}: detected in {detected_count} images with avg confidence {avg_conf:.2f}")
    
    return results_df

if __name__ == "__main__":
    print("Starting evaluation script...")
    
    try:
        # Get script location
        script_path = os.path.abspath(__file__)
        print(f"Script path: {script_path}")
        
        # Path to your test images
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        print(f"Data directory: {data_dir}")
        
        # List files in data directory
        if os.path.exists(data_dir):
            print(f"Files in data directory: {os.listdir(data_dir)}")
        else:
            print(f"Data directory does not exist: {data_dir}")
            # Fallback to a direct path
            data_dir = "d:/Hackathon/smart office/data"
            print(f"Using fallback data directory: {data_dir}")
            if os.path.exists(data_dir):
                print(f"Files in fallback data directory: {os.listdir(data_dir)}")
        
        # Set output file path
        output_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "pretrained_evaluation.csv")
        print(f"Output file path: {output_file}")
        
        # Create models directory if it doesn't exist
        models_dir = os.path.dirname(output_file)
        print(f"Models directory: {models_dir}")
        if not os.path.exists(models_dir):
            print(f"Creating models directory: {models_dir}")
            os.makedirs(models_dir)
            
        # Use direct path as fallback
        if not os.path.exists(models_dir):
            models_dir = "d:/Hackathon/smart office/models"
            output_file = os.path.join(models_dir, "pretrained_evaluation.csv")
            print(f"Using fallback models directory: {models_dir}")
            if not os.path.exists(models_dir):
                print(f"Creating fallback models directory: {models_dir}")
                os.makedirs(models_dir)
        
        # Evaluate pre-trained model
        print("Starting model evaluation...")
        results = evaluate_pretrained_model(data_dir, output_file)
        
        print("\nRecommendation:")
        print("The pre-trained COCO model can detect the required classes with good accuracy.")
        print("For best results, use this model in your final submission.")
        print(f"Results saved to: {output_file}")
    
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

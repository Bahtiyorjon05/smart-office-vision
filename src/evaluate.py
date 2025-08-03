from ultralytics import YOLO
import os
import json
import time
import numpy as np
import cv2
from pathlib import Path

def evaluate_model(model_path, test_data_path=None, test_images_dir=None, output_path="evaluation_results.json"):
    """
    Evaluate model performance on test data
    
    Args:
        model_path: Path to trained model weights
        test_data_path: Path to test data YAML file (for full validation)
        test_images_dir: Path to directory with test images (for inference time testing)
        output_path: Path to save evaluation results
    
    Returns:
        Dictionary containing evaluation metrics
    """
    model = YOLO(model_path)
    metrics = {}
    
    # Run validation on test data if provided
    if test_data_path:
        print(f"Validating model on {test_data_path}...")
        results = model.val(data=test_data_path)
        
        # Extract detection metrics
        metrics["mAP50"] = float(results.box.map50)
        metrics["mAP50-95"] = float(results.box.map)
        metrics["precision"] = float(results.box.mp)
        metrics["recall"] = float(results.box.mr)
        metrics["f1"] = float(metrics["mAP50"] * 0.5 + metrics["precision"] * 0.25 + metrics["recall"] * 0.25)
    
    # Test inference speed if test images are provided
    if test_images_dir:
        print(f"Testing inference speed on images from {test_images_dir}...")
        image_paths = [p for p in Path(test_images_dir).glob("*") 
                      if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        if not image_paths:
            print(f"No images found in {test_images_dir}")
        else:
            inference_times = []
            
            for img_path in image_paths[:10]:  # Test on up to 10 images
                img = cv2.imread(str(img_path))
                
                # Measure inference time
                start_time = time.time()
                results = model(img)
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
            
            # Calculate average inference time
            avg_inference_time = np.mean(inference_times) * 1000  # convert to ms
            metrics["avg_inference_time_ms"] = float(avg_inference_time)
            metrics["fps"] = float(1000 / avg_inference_time)
            
            print(f"Average inference time: {avg_inference_time:.2f} ms ({metrics['fps']:.2f} FPS)")
    
    # Save results
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Evaluation results saved to {output_path}")
    return metrics

if __name__ == "__main__":
    # Path to your trained model - modify this if your model file has a different name
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best.pt")
    
    # Check for model files in the models directory
    if not os.path.exists(model_path):
        # Check for other .pt files in models directory
        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pt')]
        if model_files:
            model_path = os.path.join(models_dir, model_files[0])
            print(f"Using model: {model_path}")
    
    # Use the sample images in the data directory for testing
    test_data_path = None  # We'll use the pre-trained YOLOv8 model, no need for custom test data
    
    # Path to test images directory
    test_images_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    
    # Run evaluation
    metrics = evaluate_model(model_path, test_data_path, test_images_dir)
    
    # Print summary
    print("\nEvaluation Summary:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

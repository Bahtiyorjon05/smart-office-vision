from ultralytics import YOLO
import os

def setup_coco_dataset():
    """
    Use the COCO dataset for training
    
    Returns:
        Path to the COCO dataset configuration
    """
    # COCO dataset is built into YOLOv8
    return "coco.yaml"

def train_model(data_yaml_path, epochs=50, img_size=640, batch_size=16, model_size='n'):
    """
    Train YOLOv8 model on office object dataset
    
    Args:
        data_yaml_path: Path to data.yaml file
        epochs: Number of training epochs
        img_size: Input image size for the model
        batch_size: Training batch size
        model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
    
    Returns:
        Trained YOLO model
    """
    # Create models directory if it doesn't exist
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models'), exist_ok=True)
    
    # Load a pre-trained YOLOv8 model
    model = YOLO(f'yolov8{model_size}.pt')
    
    # Train the model
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name='office_detector',
        project=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    )
    
    # Copy best model to models directory for easy access
    best_model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                                  'models', 'office_detector', 'weights', 'best.pt')
    if os.path.exists(best_model_path):
        import shutil
        shutil.copy(best_model_path, 
                   os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'best.pt'))
    
    return model

if __name__ == "__main__":
    # Setup dataset using COCO
    data_path = setup_coco_dataset()
    
    # Train model
    model = train_model(
        data_yaml_path=data_path,
        epochs=50,
        img_size=640,
        batch_size=16,
        model_size='n'  # Use 'n' (nano) for faster training, 's', 'm', 'l', or 'x' for better accuracy
    )
    
    print(f"Training complete! Model saved to models/office_detector/weights/")

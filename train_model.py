from ultralytics import YOLO

# Path to the YAML configuration
data_path = "C:\\Users\\All the Best\\Desktop\\BRAIN_YOLO_Alz\BRAIN_YOLO\\dataset\\data.yaml"

# Load a pretrained YOLOv8 model
model = YOLO("yolov8n.pt")  # Start with YOLOv8 nano model for faster training

# Train the model
model.train(
    data=data_path,         # Path to the data.yaml
    epochs=10,              # Number of training epochs
    imgsz=320,              # Input image size
    batch=8,                # Batch size
    project="models",       # Directory to save training results
    name="brain_tumor_v8",  # Model name
    workers=4               # Use 4 workers for data loading
)

# Evaluate the model on test data
metrics = model.val()

# Print evaluation metrics
print("Validation Metrics:", metrics)



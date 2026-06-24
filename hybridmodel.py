import torch
import os
from ultralytics import YOLO
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

# Path to YAML configuration
data_path = "C:\\Users\\All the Best\\Desktop\\BRAIN_YOLO_Alz\BRAIN_YOLO\\dataset\\datanew.yaml"

# Load a pretrained YOLOv8 model
yolo_model = YOLO("yolov8n.pt")  # Using YOLOv8 nano model

# Train YOLO model
yolo_model.train(
    data=data_path,         # Path to dataset
    epochs=10,              # Training epochs
    imgsz=320,              # Image size
    batch=8,                # Batch size
    project="models",       # Save directory
    name="brain_tumor_v8",  # Model name
    workers=4               # Workers for data loading
)

# Load a pretrained CNN model (ResNet for tumor stage classification)
cnn_model = models.resnet18(pretrained=True)
num_ftrs = cnn_model.fc.in_features
cnn_model.fc = nn.Linear(num_ftrs, 3)  # 3 stages: Early, Mid, Late
cnn_model.load_state_dict(torch.load("cnn_tumor_stage.pth"))  # Load trained weights
cnn_model.eval()  # Set model to evaluation mode

# Define preprocessing for CNN model
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def classify_tumor_stage(image_path):
    """ Classify tumor stage using CNN """
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # Add batch dimension
    
    with torch.no_grad():
        output = cnn_model(image)
        _, predicted = torch.max(output, 1)

    stage_labels = ["Early Stage", "Mid Stage", "Late Stage"]
    return stage_labels[predicted.item()]

print("Hybrid Model Training Completed ✅")

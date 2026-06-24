# # # from flask import Flask, request, render_template, redirect, url_for
# # # from PIL import Image
# # # from ultralytics import YOLO
# # # import os
# # # import cv2

# # # app = Flask(__name__)
# # # UPLOAD_FOLDER = "static/uploads/"
# # # PRED_FOLDER = "static/predictions/"
# # # MODEL_PATH = "models/brain_tumor_v8/weights/best.pt"

# # # # Ensure directories exist
# # # os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# # # os.makedirs(PRED_FOLDER, exist_ok=True)

# # # # Load YOLOv8 model
# # # model = YOLO(MODEL_PATH)

# # # @app.route("/", methods=["GET", "POST"])
# # # def index():
# # #     if request.method == "POST":
# # #         # Upload the image
# # #         if "file" not in request.files:
# # #             return redirect(request.url)
# # #         file = request.files["file"]
# # #         if file.filename == "":
# # #             return redirect(request.url)
        
# # #         if file:
# # #             img_path = os.path.join(UPLOAD_FOLDER, file.filename)
# # #             file.save(img_path)
            
# # #             # Run prediction
# # #             results = model.predict(img_path, save=True, conf=0.5, project=PRED_FOLDER)
# # #             prediction_image = os.path.join(PRED_FOLDER, "predict", file.filename)
            
# # #             return render_template("index.html", image_path=prediction_image)
    
# # #     return render_template("index.html", image_path=None)

# # # if __name__ == "__main__":
# # #     app.run(debug=True)

# # from flask import Flask, request, render_template, redirect, url_for
# # from ultralytics import YOLO
# # import os

# # app = Flask(__name__)
# # UPLOAD_FOLDER = "static/uploads/"
# # PRED_FOLDER = "static/predictions/"
# # MODEL_PATH = "models/brain_tumor_v8/weights/best.pt"

# # # Ensure directories exist
# # os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# # os.makedirs(PRED_FOLDER, exist_ok=True)

# # # Load YOLOv8 model
# # model = YOLO(MODEL_PATH)

# # @app.route("/", methods=["GET", "POST"])
# # def index():
# #     if request.method == "POST":
# #         # Check if a file is uploaded
# #         if "file" not in request.files:
# #             return redirect(request.url)
        
# #         file = request.files["file"]
# #         if file.filename == "":
# #             return redirect(request.url)
        
# #         if file:
# #             # Save the uploaded image
# #             img_path = os.path.join(UPLOAD_FOLDER, file.filename)
# #             file.save(img_path)
            
# #             # Run YOLO prediction and save output
# #             results = model.predict(img_path, save=True, conf=0.5, project=PRED_FOLDER, name="predict")
            
# #             # Retrieve dynamically created prediction folder (e.g., predict, predict2, etc.)
# #             latest_prediction_folder = os.path.join(PRED_FOLDER, "predict")
# #             predicted_image_path = os.path.join(latest_prediction_folder, file.filename)
            
# #             # Replace backslashes with forward slashes for browser compatibility
# #             predicted_image_path = predicted_image_path.replace("\\", "/")
            
# #             return render_template("index.html", image_path=predicted_image_path)
    
# #     # Render the initial page without an image
# #     return render_template("index.html", image_path=None)

# # if __name__ == "__main__":
# #     app.run(debug=True)

# from flask import Flask, request, render_template, redirect, url_for
# from ultralytics import YOLO
# import os
# import glob

# app = Flask(__name__)
# UPLOAD_FOLDER = "static/uploads/"
# PRED_FOLDER = "static/predictions/"
# MODEL_PATH = "models/brain_tumor_v8/weights/best.pt"

# # Ensure directories exist
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(PRED_FOLDER, exist_ok=True)

# # Load YOLOv8 model
# model = YOLO(MODEL_PATH)

# def get_latest_prediction_folder(base_folder):
#     """
#     Find the most recently created prediction folder.
#     """
#     folders = [d for d in glob.glob(f"{base_folder}/*") if os.path.isdir(d)]
#     if not folders:
#         return None
#     latest_folder = max(folders, key=os.path.getctime)
#     return latest_folder

# @app.route("/", methods=["GET", "POST"])
# def index():
#     result_text = None
#     if request.method == "POST":
#         # Check if a file is uploaded
#         if "file" not in request.files:
#             return redirect(request.url)
        
#         file = request.files["file"]
#         if file.filename == "":
#             return redirect(request.url)
        
#         if file:
#             # Save the uploaded image
#             img_path = os.path.join(UPLOAD_FOLDER, file.filename)
#             file.save(img_path)
            
#             # Run YOLO prediction
#             #model.predict(img_path, save=True, conf=0.5, project=PRED_FOLDER, name="predict")
#             results = model.predict(img_path, save=True, conf=0.5, project=PRED_FOLDER, name="predict")
#             # Retrieve the latest prediction folder
#             latest_prediction_folder = get_latest_prediction_folder(PRED_FOLDER)
#             if not latest_prediction_folder:
#                 return "Error: Prediction folder not found", 500
            
#             # Construct path to the predicted image
#             predicted_image_path = os.path.join(latest_prediction_folder, file.filename)
            
#             # Replace backslashes with forward slashes for browser compatibility
#             predicted_image_path = predicted_image_path.replace("\\", "/")

#             detections = results[0].boxes.data  # Extract bounding box results
#             if len(detections) == 0:
#                 result_text = "No Tumor Detected"
#             else:
#                 # Assuming the label is provided (e.g., "meningioma")
#                 tumor_types = set()
#                 for box in detections:
#                     label = int(box[5])  # Class index
#                     tumor_name = results[0].names[label]  # Get label name from model
#                     tumor_types.add(tumor_name)
#                 result_text = f"Tumor Detected: {', '.join(tumor_types)}"
            
#             return render_template("index.html", image_path=predicted_image_path,result_text=result_text)
    
#     # Render the initial page without an image
#     return render_template("index.html", image_path=None)

# if __name__ == "__main__":
#     app.run(debug=True)
from flask import Flask, render_template, request, jsonify, redirect, url_for
from ultralytics import YOLO
import os
import glob

app = Flask(__name__)

# Paths
DATA_PATH = "C:\\Users\\All the Best\\Desktop\\BRAIN_YOLO_Alz\BRAIN_YOLO\\dataset\\data.yaml";
MODEL_DIR = "models"
MODEL_NAME = "brain_tumor_v8_TEST"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME, "weights", "best.pt")
# app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads/"
PRED_FOLDER = "static/predictions/"
MODEL_PATH = "models/brain_tumor_v8/weights/best.pt"

model = YOLO(MODEL_PATH)
# Home Page

def get_latest_prediction_folder(base_folder):
    """
    Find the most recently created prediction folder.
    """
    folders = [d for d in glob.glob(f"{base_folder}/*") if os.path.isdir(d)]
    if not folders:
        return None
    latest_folder = max(folders, key=os.path.getctime)
    return latest_folder
@app.route("/")
def home():
    return render_template("home.html")

# Training Page
@app.route("/training")
def training():
    return render_template("training.html")

@app.route("/train", methods=["POST"])
def train_model():
    model = YOLO("yolov8n.pt")
    model.train(
        data=DATA_PATH,
        epochs=10,
        imgsz=320,
        batch=8,
        project=MODEL_DIR,
        name=MODEL_NAME,
        workers=4
    )
    return jsonify({"message": "Training completed successfully!"})

@app.route("/metrics", methods=["POST"])
def get_metrics():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not trained yet!"})
    model = YOLO(MODEL_PATH)
    metrics = model.val()
    result = {
        "accuracy": metrics.box.map,  # Mean Average Precision
        "f1_score": metrics.box.f1,
        "confusion_matrix": metrics.box.confusion_matrix.tolist()
    }
    return jsonify(result)

# Prediction Page
# Prediction Page
@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result_text = None
    if request.method == "POST":
        # Check if a file is uploaded
        if "file" not in request.files:
            return redirect(request.url)
        
        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)
        
        if file:
            # Save the uploaded image
            img_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(img_path)
            
            # Run YOLO prediction
            results = model.predict(img_path, save=True, conf=0.5, project=PRED_FOLDER, name="predict")
            
            # Retrieve the latest prediction folder
            latest_prediction_folder = get_latest_prediction_folder(PRED_FOLDER)
            if not latest_prediction_folder:
                return "Error: Prediction folder not found", 500
            
            # Construct path to the predicted image
            predicted_image_path = os.path.join(latest_prediction_folder, file.filename)
            
            # Replace backslashes with forward slashes for browser compatibility
            predicted_image_path = predicted_image_path.replace("\\", "/")

            detections = results[0].boxes.data  # Extract bounding box results
            if len(detections) == 0:
                result_text = "No Tumor Detected"
            else:
                # Assuming the label is provided (e.g., "meningioma")
                tumor_types = set()
                for box in detections:
                    label = int(box[5])  # Class index
                    tumor_name = results[0].names[label]  # Get label name from model
                    tumor_types.add(tumor_name)
                result_text = f"Tumor Detected: {', '.join(tumor_types)}"
            
            return render_template("prediction.html", image_path=predicted_image_path, result_text=result_text)
    
    # Render the initial page without an image
    return render_template("prediction.html", image_path=None, result_text=None)


if __name__ == "__main__":
    app.run(debug=True)

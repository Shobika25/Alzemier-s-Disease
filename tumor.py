
from flask import Flask, render_template, request, jsonify, redirect, url_for
from ultralytics import YOLO
import os
import glob
import cv2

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
            predicted_image_path = predicted_image_path.replace("\\", "/")  # Browser-friendly

            detections = results[0].boxes.data  # Extract bounding box results

            # Tumor stage classification thresholds
            stage_labels = ["Early Stage", "Mid Stage", "Late Stage"]
            tumor_types = set()
            tumor_stage_info = {}  # To store stage per tumor

            # Read image
            img = cv2.imread(img_path)

            if len(detections) == 0:
                # Handle No Tumor
                dementia_stage = "Non Dementia"
                treatment = "Aerobic exercises (walking, jogging) and Brain activities (puzzles, reading)."
                result_text = f"Detected: {dementia_stage} → Suggested Treatment: {treatment}"
                
                # Save image as is
                pred_image_path = os.path.join(PRED_FOLDER, file.filename)
                cv2.imwrite(pred_image_path, img)
                pred_image_path = pred_image_path.replace("\\", "/")
                return render_template("prediction.html", image_path=pred_image_path, result_text=result_text)

            # Process detections
            for box in detections:
                x1, y1, x2, y2, _, class_id = box
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])  # Convert to int

                tumor_name = results[0].names[int(class_id)].lower()
                tumor_types.add(tumor_name)

                # Tumor size
                width = x2 - x1
                height = y2 - y1
                area = width * height

                # Determine stage
                if area < 5000:
                    tumor_stage = stage_labels[0]
                elif area < 20000:
                    tumor_stage = stage_labels[1]
                else:
                    tumor_stage = stage_labels[2]
                
                tumor_stage_info[tumor_name] = tumor_stage

                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(img, f"({area}px²)", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Save annotated image
            pred_image_path = os.path.join(PRED_FOLDER, file.filename)
            cv2.imwrite(pred_image_path, img)
            pred_image_path = pred_image_path.replace("\\", "/")

            # Mapping dictionary with treatment suggestions
            tumor_to_dementia_treatment = {
                "glioma": {
                    "stage": "Mild Dementia",
                    "treatment": "Supervised exercise and Coordination & cognitive tasks."
                },
                "meningioma": {
                    "stage": "Moderate Dementia",
                    "treatment": "Assisted movement and Relaxation & sensory activities."
                },
                "pituitary tumor": {
                    "stage": "Very Mild Dementia",
                    "treatment": "Light physical activity (brisk walking) and Memory exercises."
                },
                "no tumor": {
                    "stage": "Non Dementia",
                    "treatment": "Aerobic exercises (walking, jogging) and Brain activities (puzzles, reading)."
                }
            }

            # Build result text
            mapped_results = []
            for t in tumor_types:
                dementia_stage = tumor_to_dementia_treatment.get(t, {}).get("stage", t)
                treatment = tumor_to_dementia_treatment.get(t, {}).get("treatment", "Consult doctor for further guidance.")
                tumor_stage_label = tumor_stage_info.get(t, "")
                mapped_results.append(f"{dementia_stage} - {tumor_stage_label} → Suggested Treatment: {treatment}")

            result_text = f"Detected: {', '.join(mapped_results)}"
            print(result_text)

            return render_template("prediction.html", image_path=pred_image_path, result_text=result_text)

    return render_template("prediction.html", image_path=None, result_text=None)
# @app.route("/prediction", methods=["GET", "POST"])
# def prediction():
#     result_text = None
#     if request.method == "POST":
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
#                 return render_template("prediction.html", image_path=predicted_image_path, result_text=result_text)

#             # Read image using OpenCV
#             img = cv2.imread(img_path)

#             # Tumor stage classification thresholds
#             stage_labels = ["Early Stage", "Mid Stage", "Late Stage"]
#             tumor_types = set()

#             for box in detections:
#                 x1, y1, x2, y2, _, class_id = box
#                 x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])  # Convert to integer
                
#                 # Get tumor type
#                 tumor_name = results[0].names[int(class_id)]
#                 tumor_types.add(tumor_name)

#                 # Calculate tumor size (bounding box area)
#                 width = x2 - x1
#                 height = y2 - y1
#                 area = width * height

#                 # Determine stage based on bounding box size
#                 if area < 5000:
#                     tumor_stage = stage_labels[0]  # Early Stage
#                 elif area < 20000:
#                     tumor_stage = stage_labels[1]  # Mid Stage
#                 else:
#                     tumor_stage = stage_labels[2]  # Late Stage

#                 # Draw bounding box and label
#                 cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Green box
#                 #cv2.putText(img, f"{tumor_name}, {tumor_stage} ({area}px²)", (x1, y1 - 10),
#                 cv2.putText(img, f"({area}px²)", (x1, y1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#             # Save modified image with bounding box
#             pred_image_path = os.path.join(PRED_FOLDER, file.filename)
#             cv2.imwrite(pred_image_path, img)

#             # Convert to web-friendly path
#             pred_image_path = pred_image_path.replace("\\", "/")

#             # Mapping dictionary
#             tumor_to_dementia = {
#                 "glioma": "Mild Dementia",
#                 "meningioma": "Moderate Dementia",
#                 "pituitary Tumor": "Very Mild Dementia",
#                 "no Tumor": "Non Dementia"
#             }

#             # Replace tumor types with mapped values
#             mapped_types = [tumor_to_dementia.get(t, t) for t in tumor_types]

#             # Display result
#             result_text = f"Detected: {', '.join(mapped_types)}"
#             print(result_text,mapped_types)
#             return render_template("prediction.html", image_path=pred_image_path, result_text=result_text)

#     return render_template("prediction.html", image_path=None, result_text=None)

if __name__ == "__main__":
    app.run(debug=True)

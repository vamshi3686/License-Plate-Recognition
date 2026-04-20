from roboflow import Roboflow
from ultralytics import YOLO
from roboflow.adapters.rfapi import workspace_search
import shutil, os
#For data loading
rf = Roboflow(api_key="obSTSxGEbJzKOvVq6xmL")
project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
version = project.version(4)
dataset = version.download("yolov8")
  #model training
model=YOLO('yolov8n.pt')

results=model.train(
    data=dataset.location + "/data.yaml",
    epochs=5,
    imgsz=640,
    batch=16,
    workers=2,
    device=0
)

os.makedirs('saved_models', exist_ok=True)
shutil.copy("runs/detect/train/weights/best.pt",
            "saved_models/license_plate_best.pt")
shutil.copy("runs/detect/train/weights/last.pt",
            "saved_models/license_plate_last.pt")

print('Weights saved in saved_models/')



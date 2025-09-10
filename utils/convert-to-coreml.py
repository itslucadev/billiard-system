from ultralytics import YOLO

model = YOLO("detection-v1/weights/best.pt")

# Export the model to CoreML format
model.export(format="coreml")  # creates 'yolo11n.mlpackage'

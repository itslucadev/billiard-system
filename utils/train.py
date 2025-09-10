from ultralytics import YOLO

# Load a COCO-pretrained RT-DETR-l model
model = YOLO("yolo11n.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(
    data="training_data/data.yaml", epochs=100, imgsz=640, device="mps"
)

# Run inference with the RT-DETR-l model on the 'bus.jpg' image
results = model("assets/table-8-ball-racked.png")

from ultralytics import FastSAM

# Load model
model = FastSAM("FastSAM-s.pt")  # Path to model

# Load image
video_path = "assets/small-3.mp4"

results = model.track(source=video_path, persist=True, save=True)

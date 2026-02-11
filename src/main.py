from ultralytics import YOLO

# Load a model
coco_model = YOLO('yolov11n.pt')  
license_plate_model = YOLO('./artifacts/train/weights/best.pt')



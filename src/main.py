from ultralytics import YOLO
import cv2 as cv
from sort.sort import *
from utils import get_car, read_license_plate, write_csv

results = {}

mot_tracker = Sort()

# Load a model
coco_model = YOLO('./artifacts/yolo11n.pt')  
license_plate_model = YOLO('./artifacts/runs/detect/train/weights/best.pt')

# load video
cap = cv.VideoCapture('./data/traffic.mp4')

# read frames
frame_num = -1
ret = True
while ret:
    frame_num += 1
    results[frame_num] = {}
    ret, frame = cap.read()

    if ret and frame_num < 10:

        # detect cars
        car_detections = coco_model(frame, classes=[2, 3, 5, 7])[0]  # classes for car, motorcycle, bus, truck
        # print(car_results)
        car_detections_ = []
        for detection in car_detections.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = detection
            car_detections_.append((int(x1), int(y1), int(x2), int(y2), conf))
           

        # track cars
        tracked_cars = mot_tracker.update(np.asarray(car_detections_))

        # detect license plates
        license_plate_detections = license_plate_model(frame)[0]  # adjust confidence threshold as needed
        for lp in license_plate_detections.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = lp

            # assign license plates to cars
            xcar1, ycar1, xcar2, ycar2, car_id = get_car(lp, tracked_cars)

            if car_id == -1:
                continue

            # crop license plates
            license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]


            # process license plates with OCR
            license_plate_crop_gray = cv.cvtColor(license_plate_crop, cv.COLOR_BGR2GRAY)
            _, license_plate_crop_thresh = cv.threshold(license_plate_crop_gray, 64, 255, cv.THRESH_BINARY_INV)

            # read license plate numbers
            license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)

            if license_plate_text is not None:
                results[frame_num][car_id] = {'car': {'bbox': [int(xcar1), int(ycar1), int(xcar2), int(ycar2)]},
                                              'license_plate': {'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                                                'text': license_plate_text,
                                                                'bbox_score': conf,
                                                                'text_score': license_plate_text_score}}
                
    else:
        break

# write results to csv
write_csv(results, './artifacts/results.csv')
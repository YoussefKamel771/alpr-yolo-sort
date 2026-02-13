# 🚗 Automatic License Plate Recognition (ALPR) System

### YOLO + SORT Tracking + EasyOCR + Visualization

This project implements a full **Automatic License Plate Recognition (ALPR)** pipeline for traffic videos using:

* **YOLO (Ultralytics)** for vehicle detection
* **Custom YOLO model** for license plate detection
* **SORT** for multi-object tracking
* **EasyOCR** for license plate text recognition
* **Interpolation** to fill missing detections
* **Visualization module** to generate an annotated output video

---

## ✨ Key Features

✅ Detect vehicles (cars, buses, trucks, motorcycles)
✅ Track each vehicle across frames with a unique ID
✅ Detect license plates inside each tracked vehicle
✅ Extract license numbers using OCR
✅ Save results into CSV format
✅ Interpolate missing bounding boxes for smooth tracking
✅ Generate final annotated video with plate numbers displayed

---

## 🧠 System Pipeline

### Step 1: Vehicle Detection

YOLO detects vehicles from COCO classes:

* Car
* Motorcycle
* Bus
* Truck

### Step 2: Multi-Object Tracking

SORT assigns consistent IDs to vehicles across frames.

### Step 3: License Plate Detection

A custom-trained YOLO model detects plates.

### Step 4: OCR Recognition

EasyOCR reads plate text with format correction.

### Step 5: Missing Frame Interpolation

Bounding boxes are interpolated when detections are missing.

### Step 6: Visualization

Final output video shows:

* Vehicle tracking borders
* Plate bounding boxes
* License number text overlay

---

## 📂 Project Structure

```
src/
│
├── main.py                       # Detection + Tracking + OCR pipeline
├── utils.py                      # Helper functions (OCR + CSV + car assignment)
│
├── add_missing_data.py           # Interpolates missing bounding boxes
├── visualize.py                  # Creates annotated output video
│
├── sort/
│   └── sort.py                   # SORT tracker implementation
│
├── data/
│   ├── traffic.mp4               # Input traffic video
│   └── out.mp4                   # Final annotated output video
│
├── artifacts/
│   ├── yolo11n.pt                # Pretrained COCO vehicle model
│   ├── runs/detect/train/...     # Custom license plate YOLO model
│   ├── results.csv               # Raw detection results
│   └── results_interpolated.csv  # Results after interpolation
│
├──notebooks/
|  |──train_yolov11.ipynb
|
README.md
```
---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/YoussefKamel771/alpr-yolo-sort.git
cd alpr-yolo-sort
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

clone SORT repo:

```bash
git clone https://github.com/abewley/sort.git
```

---

## 🚀 Usage Guide

---

# ✅ Step 1: Run Detection + Tracking + OCR

This generates the raw CSV file:

```bash
python main.py
```

Output:

```
artifacts/results.csv
```

---

# ✅ Step 2: Fill Missing Frames (Interpolation)

To smooth bounding boxes across frames:

```bash
python add_missing_data.py
```

Output:

```
artifacts/results_interpolated.csv
```

---

# ✅ Step 3: Visualize Final Output Video

Generate annotated video with tracking + license numbers:

```bash
python visualize.py
```

Output:

```
data/out.mp4
```

---

## 📊 Output Format

### results.csv

| frame_nmr | car_id | car_bbox | license_plate_bbox | plate_score | license_number | text_score |
| --------- | ------ | -------- | ------------------ | ----------- | -------------- | ---------- |

Example:

```
12, 3, [100 200 400 500], [150 420 250 470], 0.91, ABC1234, 0.87
```

---

## 🔍 OCR Format Correction

The OCR module fixes common misreads:

| OCR Output | Corrected |
| ---------- | --------- |
| O → 0      | I → 1     |
| A → 4      | S → 5     |
| G → 6      | J → 3     |

This improves recognition accuracy.

---

## 🎥 Visualization Output

The final video includes:

* Green bordered tracked vehicles
* Red license plate boxes
* Cropped plate preview above the car
* Plate number printed clearly

Saved as:

```
data/out.mp4
```

---

## 🏋️ Models Used

### Vehicle Detection Model

Pretrained YOLO:

```
artifacts/yolo11n.pt
```

### License Plate Detection Model

Custom-trained YOLO:

```
artifacts/runs/detect/train/weights/best.pt
```

---

## 🚧 Future Improvements

* Real-time webcam support
* Better OCR using CRNN / Transformer models
* Support Arabic license plates
* Export results into JSON / Database
* Deploy as a Streamlit or FastAPI app

---

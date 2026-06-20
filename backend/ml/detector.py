# detector.py
# -----------
# The "eyes" of the damage assessment system.
#
# What it does:
#   1. Loads the YOLOv8 model from models/yolov8n.pt
#   2. Takes a car image as input
#   3. Runs the model on the image
#   4. Returns a structured list of everything detected
#      (object name, confidence score, location on image, size)
#
# Think of it like this:
#   You hand it a photo → it hands back a report of what it saw

from ultralytics import YOLO   # YOLOv8 — the detection engine
import cv2                      # OpenCV — reads images, draws boxes
from pathlib import Path        # Checks if a file path exists
import os                       # Builds file paths across platforms


# ── Where is the weights file? ─────────────────────────────────────
# os.path.dirname(__file__) = the folder THIS file is in
#   → backend/ml/
# ../../models = go up two levels, into models/
#   → models/yolov8n.pt
#
# This means no matter where you run the script from,
# it always finds the weights correctly.
WEIGHTS_PATH = os.path.join(
    os.path.dirname(__file__), "../../models/yolov8n.pt"
)


# ── DamageDetector class ───────────────────────────────────────────
# A "class" is a reusable blueprint.
# We create it once, then call .detect() on any image we want.
#
# Usage example:
#   detector = DamageDetector()       ← loads the model
#   result   = detector.detect("car.jpg")  ← runs detection
class DamageDetector:

    def __init__(self, weights_path: str = WEIGHTS_PATH):
        # __init__ runs automatically when you do DamageDetector()
        # It loads the YOLOv8 model into memory
        # This takes 1-2 seconds — only happens once at startup
        print(f"  Loading model from: {weights_path}")
        self.model = YOLO(weights_path)
        print("  Model ready.")


    def detect(self, image_path: str) -> dict:
        """
        Runs detection on one image.

        Input:
            image_path → full path to a jpg/png image

        Output:
            A dictionary containing:
            {
                "image_path": "car.jpg",
                "image_size": { "width": 1280, "height": 720 },
                "total_detections": 3,
                "detections": [
                    {
                        "class_name":  "car",
                        "confidence":  0.92,
                        "bbox":        { x1, y1, x2, y2 },
                        "area_percent": 45.2
                    },
                    ...
                ]
            }
        """

        # ── 1. Make sure the image file exists ─────────────────
        # If someone passes a wrong path, stop here with a
        # clear message instead of a confusing crash later
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")


        # ── 2. Run YOLOv8 on the image ──────────────────────────
        # This is the actual AI detection step
        # verbose=False = don't print internal debug logs
        results = self.model(image_path, verbose=False)

        # results is a list (one entry per image passed in)
        # Since we only passed one image, we always take [0]
        result = results[0]


        # ── 3. Loop through every detected object ───────────────
        detections = []

        for box in result.boxes:

            # What class was detected?
            # class_id is a number e.g. 2
            # class_name is the label e.g. "car"
            class_id   = int(box.cls[0])
            class_name = self.model.names[class_id]

            # How confident is the model? (0.0 = not sure, 1.0 = certain)
            # e.g. 0.91 means "91% sure this is a car"
            confidence = float(box.conf[0])

            # Where on the image is the detected object?
            # x1,y1 = top-left corner of the box (in pixels)
            # x2,y2 = bottom-right corner of the box (in pixels)
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # How much of the image does this box cover?
            # A tiny scratch = ~2%, a smashed hood = ~35%
            # We use this later in severity classification
            img_area     = result.orig_shape[0] * result.orig_shape[1]
            box_area     = (x2 - x1) * (y2 - y1)
            area_percent = round((box_area / img_area) * 100, 2)

            # Add this detection to our list
            detections.append({
                "class_id":    class_id,
                "class_name":  class_name,
                "confidence":  round(confidence, 3),
                "bbox": {
                    "x1": round(x1),
                    "y1": round(y1),
                    "x2": round(x2),
                    "y2": round(y2),
                },
                "area_percent": area_percent,
            })

        # Sort by confidence — most confident detections first
        detections.sort(key=lambda x: x["confidence"], reverse=True)


        # ── 4. Return everything as a clean dictionary ──────────
        return {
            "image_path": image_path,
            "image_size": {
                "width":  result.orig_shape[1],
                "height": result.orig_shape[0],
            },
            "total_detections": len(detections),
            "detections":       detections,
        }


    def detect_and_annotate(self, image_path: str, output_path: str) -> dict:
        """
        Same as detect() but also saves a copy of the image
        with coloured bounding boxes drawn on it.

        This annotated image is what the frontend will show
        the user — so they can SEE exactly where damage was found.

        Input:
            image_path  → path to original image
            output_path → where to save the annotated copy

        Output:
            Same dictionary as detect() but with an extra field:
            "annotated_image": "backend/uploads/annotated_output.jpg"
        """

        # ── 1. Run detection first ──────────────────────────────
        detection_result = self.detect(image_path)

        # ── 2. Load the image into memory so we can draw on it ──
        # cv2.imread returns a numpy array (a grid of pixel values)
        image = cv2.imread(image_path)

        # ── 3. Draw a box for each detection ───────────────────
        for det in detection_result["detections"]:
            bbox = det["bbox"]

            # Label shown above the box e.g. "car 92%"
            label = f"{det['class_name']} {det['confidence']:.0%}"

            # Green colour in BGR format
            # (OpenCV uses Blue-Green-Red, not Red-Green-Blue)
            color = (0, 200, 100)

            # Draw the rectangle outline around the detected object
            cv2.rectangle(
                image,
                (bbox["x1"], bbox["y1"]),  # top-left
                (bbox["x2"], bbox["y2"]),  # bottom-right
                color,
                2                          # line thickness (pixels)
            )

            # Measure the label text size so we can draw a
            # background rectangle behind it (makes it readable)
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )

            # Draw filled background rectangle for the label
            cv2.rectangle(
                image,
                (bbox["x1"],             bbox["y1"] - label_h - 8),
                (bbox["x1"] + label_w + 4, bbox["y1"]),
                color,
                -1   # -1 = fill the rectangle (not just outline)
            )

            # Draw the label text on top of the background
            cv2.putText(
                image,
                label,
                (bbox["x1"] + 2, bbox["y1"] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,        # font size
                (0, 0, 0),  # black text
                1           # thickness
            )

        # ── 4. Save the annotated image to disk ─────────────────
        # Make sure the output folder exists first
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Write the image file
        cv2.imwrite(output_path, image)

        # Add the output path to our result dictionary
        # so the API knows where the annotated image is saved
        detection_result["annotated_image"] = output_path

        return detection_result
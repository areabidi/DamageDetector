# test_ml.py
# ----------
# Test script that runs the full ML pipeline on a single image.
#
# This lets us verify everything works BEFORE building the API.
# If this script works correctly, the API will work too —
# because the API just calls the same 3 files.
#
# Usage:
#   python backend/test_ml.py path/to/car_image.jpg
#
# Example:
#   python backend/test_ml.py test_images/damaged_car.jpg

import sys    # lets us read command line arguments
import json   # lets us print clean JSON output
import os     # lets us build file paths

# ── Tell Python where to find our ml/ files ───────────────────────
# By default Python only looks in the current folder for imports.
# We add backend/ to the search path so we can do:
#   from ml.detector import DamageDetector
# instead of having to copy the files around.
sys.path.insert(0, os.path.dirname(__file__))

# ── Import our 3 ML modules ───────────────────────────────────────
from ml.detector     import DamageDetector    # Step 1: detect objects
from ml.severity     import classify_severity  # Step 2: judge severity
from ml.cost_engine  import estimate_cost      # Step 3: estimate cost


def run_pipeline(image_path: str) -> dict:
    """
    Runs the full ML pipeline on one image.

    Steps:
        1. Load model and detect objects in the image
        2. Classify the overall damage severity
        3. Estimate repair cost and downtime
        4. Print and return the full results

    Input:
        image_path → path to a car image file

    Output:
        Full results dictionary with detections,
        severity, cost estimate, and annotated image path
    """

    print("\n" + "=" * 55)
    print("   AI DAMAGE ASSESSMENT — ML PIPELINE TEST")
    print("=" * 55)


    # ── STEP 1: Detection ──────────────────────────────────────
    # Load the YOLOv8 model and run it on the image.
    # detect_and_annotate() does two things:
    #   a) runs detection and returns the results
    #   b) saves a copy of the image with boxes drawn on it
    print(f"\n[1/3] Running detection on:")
    print(f"      {image_path}")

    # Create the detector (loads the model into memory)
    detector = DamageDetector()

    # Path where the annotated image will be saved
    # This is the image with green bounding boxes drawn on it
    annotated_output = os.path.join(
        os.path.dirname(__file__), "uploads/annotated_output.jpg"
    )

    # Run detection + annotation
    detection_result = detector.detect_and_annotate(
        image_path,
        output_path=annotated_output
    )

    # Print what was detected
    print(f"\n      Found {detection_result['total_detections']} object(s):")
    for d in detection_result["detections"]:
        print(
            f"        • {d['class_name']:<15} "
            f"confidence: {d['confidence']:.0%}   "
            f"area: {d['area_percent']}%"
        )


    # ── STEP 2: Severity Classification ───────────────────────
    # Pass the detections list to classify_severity()
    # It returns minor / moderate / severe + reason
    print(f"\n[2/3] Classifying severity...")

    severity = classify_severity(detection_result["detections"])

    print(f"\n      Severity : {severity['level'].upper()}")
    print(f"      Confidence: {severity['confidence_score']:.0%}")
    print(f"      Reason   : {severity['reason']}")
    print(f"      Counts   : {severity['detection_counts']}")


    # ── STEP 3: Cost Estimation ────────────────────────────────
    # Pass the severity result to estimate_cost()
    # It returns a cost range in USD and downtime in days
    print(f"\n[3/3] Estimating repair cost...")

    cost = estimate_cost(severity)

    print(f"\n      Cost     : ${cost['cost_estimate_usd']['min']:,}"
          f" – ${cost['cost_estimate_usd']['max']:,} USD")
    print(f"      Downtime : {cost['downtime_days']['min']}"
          f"–{cost['downtime_days']['max']} days")

    if cost["matched_parts"]:
        print(f"      Parts    : {', '.join(cost['matched_parts'])}")


    # ── Final output ───────────────────────────────────────────
    # Combine everything into one clean dictionary
    final_output = {
        "image_path":       image_path,
        "annotated_image":  detection_result.get("annotated_image"),
        "image_size":       detection_result["image_size"],
        "detections":       detection_result["detections"],
        "severity":         severity,
        "cost_estimate":    cost,
    }

    # Print the full JSON output so we can inspect every field
    print("\n" + "=" * 55)
    print("FULL JSON OUTPUT:")
    print("=" * 55)
    print(json.dumps(final_output, indent=2))

    # Also tell the user where the annotated image was saved
    print("\n" + "=" * 55)
    print(f"Annotated image saved to:")
    print(f"  {annotated_output}")
    print("=" * 55 + "\n")

    return final_output


# ── Entry point ────────────────────────────────────────────────────
# This block only runs when you call this file directly:
#   python backend/test_ml.py car.jpg
#
# It does NOT run if another file imports this one.
if __name__ == "__main__":

    # Check that the user passed an image path as an argument
    # sys.argv[0] = the script name (test_ml.py)
    # sys.argv[1] = the first argument (the image path)
    if len(sys.argv) < 2:
        print("\nUsage:")
       # print("  python backend/test_ml.py C:\Users\areab\Desktop\Side_Projects\DamageDetector\img")
        print("  python backend/test_ml.py img/car.jpg")
        print("\nExample:")
        print("  python backend/test_ml.py test_images/car.jpg\n")
        sys.exit(1)

    # Get the image path from the command line argument
    image_path = sys.argv[1]

    # Run the full pipeline
    run_pipeline(image_path)
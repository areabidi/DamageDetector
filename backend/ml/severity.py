# severity.py
# -----------
# The "judge" of the damage assessment system.
#
# What it does:
#   1. Takes the list of detections from detector.py
#   2. Looks at what was detected, how confident, how big
#   3. Returns a severity level: minor / moderate / severe
#
# This uses rule-based logic — no AI here.
# Rules are easy to read and easy to change.
#
# Severity levels:
#   minor    → surface damage, small area  (scratch, scuff)
#   moderate → visible damage, medium area (dent, bent panel)
#   severe   → structural damage, large area (crack, broken glass)


# ── Damage class categories ────────────────────────────────────────
# We group known damage types into severity buckets.
# When YOLOv8 detects something, we check which bucket it falls into.
#
# NOTE: In Phase 1 we use base YOLOv8 (trained on COCO dataset)
# so it detects general objects like "car", "truck" etc.
# In Phase 2 we swap in custom weights that detect
# "dent", "scratch", "crack" etc. directly.
# These sets are ready for Phase 2.

# Classes that indicate serious structural damage
SEVERE_CLASSES = {
    "crack",
    "broken_glass",
    "deformation",
    "crushed",
    "shattered",
}

# Classes that indicate visible but repairable damage
MODERATE_CLASSES = {
    "dent",
    "bent",
    "buckled",
    "collapsed",
}

# Classes that indicate surface-level cosmetic damage
MINOR_CLASSES = {
    "scratch",
    "scuff",
    "paint_damage",
    "chip",
    "scrape",
}


# ── Main severity function ─────────────────────────────────────────
def classify_severity(detections: list) -> dict:
    """
    Takes a list of detections and returns a severity classification.

    Input:
        detections → list of detection dicts from detector.py
        [
            {
                "class_name": "car",
                "confidence": 0.92,
                "area_percent": 45.2
            },
            ...
        ]

    Output:
        {
            "level": "moderate",
            "confidence_score": 0.87,
            "reason": "...",
            "damaged_parts": ["car", "truck"],
            "detection_counts": {
                "severe": 0,
                "moderate": 1,
                "minor": 0
            }
        }

    Decision rules (in order of priority):
        1. ANY severe class detected       → severe
        2. ANY moderate class detected     → moderate
        3. 3 or more detections total      → moderate
           (many detections = widespread damage)
        4. Large area detected (>25%)      → moderate
        5. Everything else                 → minor
    """

    # ── Handle empty detections ────────────────────────────────
    # If nothing was detected at all, return unknown
    if not detections:
        return {
            "level":            "unknown",
            "confidence_score": 0.0,
            "reason":           "No objects detected in image",
            "damaged_parts":    [],
            "detection_counts": {
                "severe":   0,
                "moderate": 0,
                "minor":    0,
            }
        }


    # ── Sort detections into buckets ───────────────────────────
    # We go through every detection and put it in the right bucket
    severe_hits   = []   # detections that match SEVERE_CLASSES
    moderate_hits = []   # detections that match MODERATE_CLASSES
    minor_hits    = []   # detections that match MINOR_CLASSES

    for det in detections:

        # Lowercase so "Scratch" and "scratch" both match
        name = det["class_name"].lower()
        conf = det["confidence"]
        area = det.get("area_percent", 0)

        # Check which bucket this detection belongs to
        if any(cls in name for cls in SEVERE_CLASSES):
            # e.g. "broken_glass" contains "broken_glass" ✓
            severe_hits.append(det)

        elif any(cls in name for cls in MODERATE_CLASSES):
            # e.g. "dent" contains "dent" ✓
            moderate_hits.append(det)

        elif any(cls in name for cls in MINOR_CLASSES):
            # e.g. "scratch" contains "scratch" ✓
            minor_hits.append(det)

        else:
            # Unknown class — use area and confidence as a proxy
            # Large detection + high confidence = probably significant
            if area > 25 or conf > 0.85:
                moderate_hits.append(det)
            else:
                minor_hits.append(det)


    # ── Apply severity rules ───────────────────────────────────
    # Rule 1: ANY severe detection → overall severity is severe
    if severe_hits:
        level  = "severe"
        reason = (
            f"Severe damage class detected: "
            f"{[d['class_name'] for d in severe_hits]}"
        )
        primary_hits = severe_hits

    # Rule 2: ANY moderate detection → moderate
    # Rule 3: 3 or more total detections → moderate
    #         (lots of detections = widespread damage)
    elif moderate_hits or len(detections) >= 3:
        level  = "moderate"
        reason = (
            f"Moderate damage detected "
            f"({len(detections)} total detections)"
        )
        primary_hits = moderate_hits if moderate_hits else detections

    # Rule 4: Everything else → minor
    else:
        level  = "minor"
        reason = (
            f"Surface level damage only "
            f"({len(minor_hits)} minor detections)"
        )
        primary_hits = minor_hits if minor_hits else detections


    # ── Calculate average confidence ──────────────────────────
    # Average confidence across ALL detections
    # Gives us a sense of how sure the model is overall
    avg_confidence = round(
        sum(d["confidence"] for d in detections) / len(detections),
        3
    )


    # ── Return the result ──────────────────────────────────────
    return {
        # The overall severity level
        "level": level,

        # How confident the model was overall (0.0 to 1.0)
        "confidence_score": avg_confidence,

        # Human readable explanation of why this severity was chosen
        "reason": reason,

        # List of all detected class names
        "damaged_parts": [d["class_name"] for d in detections],

        # Breakdown of how many detections fell in each bucket
        "detection_counts": {
            "severe":   len(severe_hits),
            "moderate": len(moderate_hits),
            "minor":    len(minor_hits),
        }
    }
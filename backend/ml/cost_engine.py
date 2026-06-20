# cost_engine.py
# --------------
# The "accountant" of the damage assessment system.
#
# What it does:
#   1. Takes the severity result from severity.py
#   2. Looks up the cost range for that severity level
#   3. Checks if any expensive parts were damaged
#   4. Applies a cost multiplier for expensive parts
#   5. Returns a cost range in USD and repair time in days
#
# Cost ranges (base, before multipliers):
#   minor    → $500   – $2,000   | 1–2 days
#   moderate → $2,000 – $8,000   | 3–7 days
#   severe   → $8,000 – $20,000  | 7–21 days


# ── Base cost ranges ───────────────────────────────────────────────
# These are the starting cost ranges before any adjustments.
# Ranges are in USD.
# Based on real-world insurance claim averages.
COST_RANGES = {
    "minor":   {"min": 500,   "max": 2_000},
    "moderate":{"min": 2_000, "max": 8_000},
    "severe":  {"min": 8_000, "max": 20_000},
    "unknown": {"min": 0,     "max": 0},
}

# ── Repair time ranges ─────────────────────────────────────────────
# How many days the car will be in the shop.
# Based on real-world repair shop averages.
DOWNTIME_RANGES = {
    "minor":   {"min": 1, "max": 2},
    "moderate":{"min": 3, "max": 7},
    "severe":  {"min": 7, "max": 21},
    "unknown": {"min": 0, "max": 0},
}

# ── Part cost multipliers ──────────────────────────────────────────
# Some parts cost more to repair than others.
# A damaged windshield costs more than a scratched bumper
# even if the severity level is the same.
#
# Multiplier of 1.0 = no change to base cost
# Multiplier of 1.4 = 40% more expensive than base
#
# We scan the detected class names for these keywords.
# If found, we apply the highest matching multiplier.
PART_MULTIPLIERS = {
    "windshield": 1.4,   # glass replacement is expensive
    "roof":       1.5,   # structural, hard to access
    "hood":       1.3,   # large panel, alignment needed
    "door":       1.2,   # hinges + alignment + glass
    "fender":     1.1,   # moderate complexity
    "headlight":  1.2,   # electronics + housing
    "taillight":  1.1,   # simpler than headlight
    "bumper":     1.0,   # most common, cheapest to fix
    "trunk":      1.1,   # moderate complexity
}


# ── Main cost estimation function ─────────────────────────────────
def estimate_cost(severity_result: dict) -> dict:
    """
    Takes severity classification output and returns
    cost and downtime estimates.

    Input:
        severity_result → dict from severity.py
        {
            "level": "moderate",
            "damaged_parts": ["car", "windshield"],
            ...
        }

    Output:
        {
            "severity_level": "moderate",
            "cost_estimate_usd": { "min": 2800, "max": 11200 },
            "downtime_days":     { "min": 3,    "max": 7     },
            "part_multiplier_applied": 1.4,
            "matched_parts": ["windshield"],
            "summary": "Severity: MODERATE | Cost: $2,800 – $11,200 ..."
        }
    """

    # ── 1. Get the severity level ──────────────────────────────
    # Pull the level out of the severity result
    # Default to "unknown" if something went wrong upstream
    level         = severity_result.get("level", "unknown")
    damaged_parts = severity_result.get("damaged_parts", [])


    # ── 2. Look up base cost and downtime ──────────────────────
    # Get the base ranges for this severity level
    # .copy() so we don't accidentally modify the original dict
    base_cost = COST_RANGES[level].copy()
    downtime  = DOWNTIME_RANGES[level].copy()


    # ── 3. Check for expensive parts ──────────────────────────
    # Scan the damaged_parts list for known expensive parts
    # If found, we'll apply that part's cost multiplier
    multiplier    = 1.0   # start with no adjustment
    matched_parts = []    # track which parts triggered a multiplier

    for part in damaged_parts:
        part_lower = part.lower()  # lowercase for matching

        for known_part, part_mult in PART_MULTIPLIERS.items():

            # Check if this known part name appears in the detected label
            # e.g. "windshield" in "front_windshield" → True
            if known_part in part_lower:
                matched_parts.append(known_part)

                # Keep the HIGHEST multiplier found
                # e.g. if both roof (1.5) and windshield (1.4) detected,
                # use 1.5 — the most expensive one dominates
                multiplier = max(multiplier, part_mult)


    # ── 4. Apply multiplier to cost range ─────────────────────
    # Multiply both min and max by the part multiplier
    # round() removes floating point weirdness e.g. 2000.0000001
    adjusted_cost = {
        "min": round(base_cost["min"] * multiplier),
        "max": round(base_cost["max"] * multiplier),
    }


    # ── 5. Build a human readable summary ─────────────────────
    # This one-liner summary is used in the report and frontend
    summary = (
        f"Severity: {level.upper()} | "
        f"Estimated cost: ${adjusted_cost['min']:,} – "
        f"${adjusted_cost['max']:,} USD | "
        f"Repair time: {downtime['min']}–{downtime['max']} days"
    )

    # Add parts info to summary if any were matched
    if matched_parts:
        summary += f" | Affected parts: {', '.join(set(matched_parts))}"


    # ── 6. Return the full result ──────────────────────────────
    return {
        # The severity level passed in
        "severity_level": level,

        # Adjusted cost range in USD
        "cost_estimate_usd": adjusted_cost,

        # Repair time range in days
        "downtime_days": downtime,

        # The multiplier we applied (1.0 = none applied)
        "part_multiplier_applied": multiplier,

        # Which parts triggered the multiplier
        "matched_parts": list(set(matched_parts)),

        # One-line human readable summary
        "summary": summary,
    }
"""
tools.py – BVRIT Chatbot Tool Definitions

Contains two callable tools with full JSON schemas:
  1. fee_calculator   – compute BVRIT tuition + hostel + NBA fee totals across years
  2. date_checker     – compare a known BVRIT academic event date against today

Why precise descriptions matter
---------------------------------
A generic description like "do math" or "check a date" gives the model no
signal about *when* to call the tool.  The model would call fee_calculator for
any arithmetic question (e.g. "2 + 2") and date_checker for any date mention
(e.g. "when was India founded?").  The BVRIT-specific descriptions below anchor
each tool to its exact purpose, so the model only calls them for BVRIT fee or
BVRIT event-date questions.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Literal


# ─────────────────────────────────────────────────────────────────────────────
# JSON SCHEMAS (for tool-calling / function-calling APIs)
# ─────────────────────────────────────────────────────────────────────────────

FEE_CALCULATOR_SCHEMA: dict = {
    "name": "fee_calculator",
    "description": (
        "Calculate the total fee payable at BVRIT HYDERABAD College of Engineering "
        "for Women for a given branch and number of years. "
        "Handles tuition fee (₹1,20,000/year), NBA surcharge (₹3,000/year for CSE, "
        "ECE, EEE), JNTUH/Misc fee (₹5,500/year), optional hostel fee, and an "
        "optional scholarship discount applied as a percentage off the tuition fee. "
        "Use this tool ONLY for BVRIT fee-related calculations such as total B.Tech "
        "cost, hostel + tuition combinations, or scholarship-adjusted fee estimates. "
        "Do NOT call this tool for general arithmetic or fee questions about other colleges."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "branch": {
                "type": "string",
                "enum": ["CSE", "ECE", "EEE", "CSM", "IT"],
                "description": (
                    "The B.Tech branch at BVRIT Hyderabad. "
                    "CSE, ECE, EEE attract an extra NBA fee of ₹3,000/year. "
                    "CSM (CSE AI&ML) and IT do not."
                ),
            },
            "years": {
                "type": "integer",
                "minimum": 1,
                "maximum": 4,
                "description": (
                    "Number of academic years to calculate fees for. "
                    "B.Tech is a 4-year program. Use 1 for a single year, 4 for total degree cost."
                ),
            },
            "include_hostel": {
                "type": "boolean",
                "description": (
                    "Set to true to include the BVRIT on-campus hostel fee in the total. "
                    "Hostel fee is in addition to tuition and is charged per year."
                ),
            },
            "hostel_fee_per_year": {
                "type": "number",
                "description": (
                    "Annual hostel fee in INR. Only used when include_hostel is true. "
                    "Provide the current hostel fee as quoted by the admissions office."
                ),
            },
            "scholarship_percent": {
                "type": "number",
                "minimum": 0,
                "maximum": 100,
                "description": (
                    "Scholarship discount as a percentage (0–100) applied to the "
                    "tuition fee component only. For example, 25 means 25% off tuition. "
                    "NBA and Misc fees are not discounted."
                ),
            },
        },
        "required": ["branch", "years"],
    },
}


DATE_CHECKER_SCHEMA: dict = {
    "name": "date_checker",
    "description": (
        "Check the status of a known BVRIT HYDERABAD academic or admission-related "
        "event date relative to today. Returns whether the event is upcoming, "
        "happening today, or already past, along with the number of days remaining "
        "or days since it occurred. "
        "Use this tool ONLY for BVRIT-specific event dates such as TS EAMCET "
        "counselling windows, autonomous exam schedules, or academic year start dates. "
        "Do NOT call this tool for general date arithmetic or dates unrelated to BVRIT."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "event_name": {
                "type": "string",
                "description": (
                    "Human-readable name of the BVRIT or TSEAMCET academic event, "
                    "e.g. 'TS EAMCET Category A Counselling', 'BVRITH Autonomous Exam Start', "
                    "'Academic Year Commencement 2025-26'."
                ),
            },
            "event_date": {
                "type": "string",
                "description": (
                    "The event date in ISO 8601 format: YYYY-MM-DD. "
                    "Example: '2025-07-15' for July 15, 2025."
                ),
            },
        },
        "required": ["event_name", "event_date"],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# TOOL IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

# Branches that attract NBA surcharge
_NBA_BRANCHES = {"CSE", "ECE", "EEE"}

TUITION_FEE_PER_YEAR   = 120_000   # ₹1,20,000 – government regulated
NBA_FEE_PER_YEAR       = 3_000     # ₹3,000    – NBA accredited branches only
JNTUH_MISC_FEE_PER_YEAR = 5_500   # ₹5,500    – all branches


def fee_calculator(
    branch: str,
    years: int,
    include_hostel: bool = False,
    hostel_fee_per_year: float = 0.0,
    scholarship_percent: float = 0.0,
) -> dict:
    """
    Compute total BVRIT fees.

    Returns a dict with a full breakdown:
      branch, years, per_year_breakdown, scholarship_savings,
      total_tuition, total_fees, per_year_total, line_items
    """
    branch = branch.upper()
    has_nba = branch in _NBA_BRANCHES

    # Per-year components
    raw_tuition     = TUITION_FEE_PER_YEAR
    discount_amount = round(raw_tuition * scholarship_percent / 100)
    net_tuition     = raw_tuition - discount_amount
    nba_fee         = NBA_FEE_PER_YEAR if has_nba else 0
    misc_fee        = JNTUH_MISC_FEE_PER_YEAR
    hostel          = hostel_fee_per_year if include_hostel else 0.0

    per_year_total = net_tuition + nba_fee + misc_fee + hostel

    # Totals
    total_fees             = per_year_total * years
    total_scholarship_savings = discount_amount * years

    line_items = {
        "Tuition Fee (per year)":          f"₹{raw_tuition:,.0f}",
        "Scholarship Discount":            f"-₹{discount_amount:,.0f} ({scholarship_percent:.0f}%)" if scholarship_percent > 0 else "None",
        "Net Tuition (per year)":          f"₹{net_tuition:,.0f}",
        "NBA Accreditation Fee (per year)": f"₹{nba_fee:,.0f}" if has_nba else "Not applicable (branch not NBA accredited)",
        "JNTUH / Misc Fee (per year)":     f"₹{misc_fee:,.0f}",
        "Hostel Fee (per year)":           f"₹{hostel:,.0f}" if include_hostel else "Not included",
        "Total per Year":                  f"₹{per_year_total:,.0f}",
        f"Total for {years} Year(s)":      f"₹{total_fees:,.0f}",
    }
    if scholarship_percent > 0:
        line_items["Total Scholarship Savings"] = f"₹{total_scholarship_savings:,.0f}"

    return {
        "branch":                   branch,
        "years":                    years,
        "has_nba_fee":              has_nba,
        "include_hostel":           include_hostel,
        "scholarship_percent":      scholarship_percent,
        "per_year_raw_tuition":     raw_tuition,
        "per_year_discount":        discount_amount,
        "per_year_net_tuition":     net_tuition,
        "per_year_nba_fee":         nba_fee,
        "per_year_misc_fee":        misc_fee,
        "per_year_hostel_fee":      hostel,
        "per_year_total":           per_year_total,
        "total_fees":               total_fees,
        "total_scholarship_savings": total_scholarship_savings,
        "line_items":               line_items,
    }


# Known BVRIT-context events with approximate dates.
# These are derived from the knowledge base and publicly known TSEAMCET cycle.
# The UI lets users pick from this list so they always have accurate event names.
KNOWN_BVRIT_EVENTS: list[dict] = [
    {
        "name":        "BVRITH Autonomous Status Granted",
        "date":        "2023-06-01",
        "description": "UGC Autonomous status granted from AY 2023-24",
        "source":      "Section 3: Accreditations",
    },
    {
        "name":        "NAAC Grade A Accreditation",
        "date":        "2020-09-01",
        "description": "NAAC Grade A (CGPA 3.23) awarded in 2020",
        "source":      "Section 3: Accreditations",
    },
    {
        "name":        "Asia Book of Records – Mental Health Event",
        "date":        "2018-03-07",
        "description": "Largest Mental Health Peer Counseling for Women",
        "source":      "Section 17: Achievements",
    },
    {
        "name":        "India Book of Records – AWS FDP",
        "date":        "2023-01-01",
        "description": "National Level FDP on Cloud Infrastructure (AWS)",
        "source":      "Section 17: Achievements",
    },
    {
        "name":        "Smart India Hackathon 2025 Win",
        "date":        "2025-12-01",
        "description": "Students won Smart India Hackathon 2025",
        "source":      "Section 17: Achievements",
    },
    {
        "name":        "TS EAMCET 2025 – Category A Counselling (Approx)",
        "date":        "2025-07-15",
        "description": "Approximate start of TS EAMCET Category A seat allotment counselling",
        "source":      "Section 8: Admissions",
    },
    {
        "name":        "TS EAMCET 2025 – Category B Admissions (Approx)",
        "date":        "2025-08-10",
        "description": "Approximate start of Category B (college-level) admissions",
        "source":      "Section 8: Admissions",
    },
    {
        "name":        "Academic Year 2025-26 Commencement (Approx)",
        "date":        "2025-09-01",
        "description": "Approximate start of the 2025-26 academic year",
        "source":      "Section 20: Academic Policies",
    },
    {
        "name":        "BVRIT Hyderabad Established",
        "date":        "2012-06-01",
        "description": "College founded under Sri Vishnu Educational Society",
        "source":      "Section 1: About the College",
    },
    {
        "name":        "Principal Lifetime Achievement Award 2024",
        "date":        "2024-01-01",
        "description": "Dr. K.V.N. Sunitha received Lifetime Achievement Award by AIMERS Society",
        "source":      "Section 17: Achievements",
    },
]


def date_checker(event_name: str, event_date: str) -> dict:
    """
    Compare an event date against today's date.

    Parameters
    ----------
    event_name  : Name of the BVRIT academic/admission event.
    event_date  : Date string in YYYY-MM-DD format.

    Returns
    -------
    dict with keys:
      event_name, event_date, today, status, days_remaining,
      days_since, message
    """
    today = date.today()

    try:
        evt_date = datetime.strptime(event_date, "%Y-%m-%d").date()
    except ValueError:
        return {
            "event_name":  event_name,
            "event_date":  event_date,
            "today":       today.isoformat(),
            "status":      "error",
            "message":     f"Invalid date format '{event_date}'. Use YYYY-MM-DD.",
        }

    delta = (evt_date - today).days

    if delta > 0:
        status  = "upcoming"
        message = f"'{event_name}' is {delta} day(s) away (on {evt_date.strftime('%d %B %Y')})."
        days_remaining = delta
        days_since     = 0
    elif delta == 0:
        status  = "today"
        message = f"'{event_name}' is happening TODAY ({evt_date.strftime('%d %B %Y')})!"
        days_remaining = 0
        days_since     = 0
    else:
        status  = "past"
        days_since = abs(delta)
        message = f"'{event_name}' was {days_since} day(s) ago (on {evt_date.strftime('%d %B %Y')})."
        days_remaining = 0

    return {
        "event_name":    event_name,
        "event_date":    evt_date.isoformat(),
        "today":         today.isoformat(),
        "status":        status,
        "days_remaining": days_remaining,
        "days_since":    days_since,
        "message":       message,
    }


# ─────────────────────────────────────────────────────────────────────────────
# WHY GENERIC DESCRIPTIONS FAIL – inline documentation
# ─────────────────────────────────────────────────────────────────────────────
#
# fee_calculator
# ──────────────
# Generic: "Calculate fees"
#   → Model calls it for "how much is a pizza?" or "compute my GPA"
#   → Model calls it when user asks fee at a different college
# Specific fix: The description names BVRIT explicitly, lists the exact fee
#   components (₹1,20,000 tuition, ₹3,000 NBA, ₹5,500 misc), and says
#   "Do NOT call this for general arithmetic or fees at other colleges."
#   This gives the model two anchors: (a) the college name, (b) the specific
#   numeric components it handles. A generic question won't match both anchors.
#
# date_checker
# ────────────
# Generic: "Check a date"
#   → Model calls it for "when is Christmas?" or "how old is Einstein?"
#   → Model calls it for any date mention regardless of BVRIT context
# Specific fix: The description restricts to "BVRIT or TSEAMCET academic event
#   dates" and gives concrete examples (TS EAMCET counselling, autonomous exam
#   schedule). The explicit "Do NOT call for general date arithmetic" phrase
#   creates a hard negative signal so the model won't fire it for off-topic dates.
#
# ─────────────────────────────────────────────────────────────────────────────


# Quick self-test when run directly
if __name__ == "__main__":
    import sys, pprint
    # Force UTF-8 output so the rupee symbol prints correctly on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== fee_calculator (CSE, 4 years, hostel 80k/yr, 25% scholarship) ===")
    result = fee_calculator(
        branch="CSE",
        years=4,
        include_hostel=True,
        hostel_fee_per_year=80_000,
        scholarship_percent=25,
    )
    pprint.pprint(result["line_items"])

    print("\n=== fee_calculator (IT, 1 year, no hostel, no scholarship) ===")
    result2 = fee_calculator(branch="IT", years=1)
    pprint.pprint(result2["line_items"])

    print("\n=== date_checker ===")
    for event in KNOWN_BVRIT_EVENTS[:3]:
        r = date_checker(event["name"], event["date"])
        print(f"  {r['status'].upper():8s} | {r['message']}")

    print("\n=== JSON Schemas ===")
    print(json.dumps(FEE_CALCULATOR_SCHEMA, indent=2))
    print(json.dumps(DATE_CHECKER_SCHEMA, indent=2))

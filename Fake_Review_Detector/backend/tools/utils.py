# backend/tools/utils.py
from datetime import datetime
from dateutil import parser

def parse_date_safe(date_str):
    """Safely parse a string to datetime."""
    try:
        return parser.parse(str(date_str))
    except Exception:
        return None

def human_time_diff(d1, d2):
    """Return human-readable time diff."""
    if not d1 or not d2:
        return "unknown"
    diff = abs((d2 - d1).total_seconds())
    if diff < 60:
        return f"{diff:.0f}s"
    elif diff < 3600:
        return f"{diff/60:.0f}min"
    elif diff < 86400:
        return f"{diff/3600:.0f}h"
    else:
        return f"{diff/86400:.1f}d"

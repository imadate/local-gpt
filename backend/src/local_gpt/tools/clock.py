"""Date and time from the server's own clock (never guessed by the model, no internet needed).

Time zones are explicit: the default comes from `default_timezone` in config.yaml (IANA name, e.g. Asia/Kolkata),
so a server running in UTC on a cloud host still answers in the user's time zone.
"""

import re
from datetime import date, datetime, timedelta, timezone as _tz
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .. import config as settings
from .registry import tool

# Common abbreviations and cities a user (or small model) might say instead of an IANA name.
ALIASES = {
    "ist": "Asia/Kolkata", "india": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata", "kolkata": "Asia/Kolkata",
    "utc": "UTC", "gmt": "UTC", "london": "Europe/London", "uk": "Europe/London", "paris": "Europe/Paris", "berlin": "Europe/Berlin",
    "dubai": "Asia/Dubai", "singapore": "Asia/Singapore", "tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo", "jst": "Asia/Tokyo",
    "sydney": "Australia/Sydney", "new york": "America/New_York", "est": "America/New_York", "edt": "America/New_York",
    "chicago": "America/Chicago", "cst": "America/Chicago", "denver": "America/Denver", "mst": "America/Denver",
    "los angeles": "America/Los_Angeles", "san francisco": "America/Los_Angeles", "pst": "America/Los_Angeles", "pdt": "America/Los_Angeles",
    "beijing": "Asia/Shanghai", "china": "Asia/Shanghai", "hong kong": "Asia/Hong_Kong", "moscow": "Europe/Moscow",
}


def resolve_zone(name: str = "") -> ZoneInfo:
    """IANA name, alias or empty (= the configured default). Raises ValueError with a helpful message."""
    key = (name or "").strip()
    if not key:
        key = settings.server()["default_timezone"]
    key = ALIASES.get(key.lower(), key)
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise ValueError(f"unknown time zone '{name}'. Use an IANA name such as Asia/Kolkata, America/New_York or UTC.") from None


def zone_in(text: str) -> str:
    """A time zone named in free text ("time in Tokyo"), or "" if none is. Longest names first ("new york" before "york")."""
    low = text.lower()
    for k in sorted(ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(k)}\b", low):
            return ALIASES[k]
    return ""


def _describe(dt: datetime) -> str:
    off = dt.utcoffset() or timedelta(0)
    mins = int(off.total_seconds() // 60)
    sign = "+" if mins >= 0 else "-"
    return (f"{dt.strftime('%A, %d %B %Y')}, {dt.strftime('%I:%M:%S %p').lstrip('0')} "
            f"{dt.tzname()} (UTC{sign}{abs(mins) // 60:02d}:{abs(mins) % 60:02d}, {dt.tzinfo})\nISO 8601: {dt.isoformat(timespec='seconds')}")


@tool
def current_datetime(timezone: str = "", days_offset: int = 0) -> str:
    """Current date and time from the server clock. (Model-facing description: prompts.yaml -> tools.current_datetime)"""
    try:
        zone = resolve_zone(timezone)
    except ValueError as e:
        return f"Error: {e}"
    now = datetime.now(_tz.utc).astimezone(zone)
    days = max(-36500, min(36500, int(days_offset or 0)))
    target = now + timedelta(days=days)
    label = "Now" if days == 0 else f"{abs(days)} day(s) {'from now' if days > 0 else 'ago'}"
    return f"{label}: {_describe(target)}"


@tool
def date_difference(start: str, end: str = "") -> str:
    """Days between two dates. (Model-facing description: prompts.yaml -> tools.date_difference)"""
    try:
        a = date.fromisoformat(start.strip())
        b = date.fromisoformat(end.strip()) if end.strip() else datetime.now(resolve_zone()).date()
    except ValueError as e:
        return f"Error: dates must look like 2026-03-15 ({e})"
    days = (b - a).days
    return f"From {a.isoformat()} to {b.isoformat()}: {abs(days)} day(s) {'later' if days >= 0 else 'earlier'} " \
           f"(about {abs(days) / 7:.1f} weeks)."

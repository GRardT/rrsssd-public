from datetime import datetime
from zoneinfo import ZoneInfo
from config import get_settings


def get_tz():
    return ZoneInfo(get_settings().timezone)


def now():
    return datetime.now(get_tz())


def naive_now():
    return datetime.now(get_tz()).replace(tzinfo=None)

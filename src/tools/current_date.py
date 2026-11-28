
from datetime import datetime


def get_current_date() -> dict:

    now = datetime.now().astimezone()

    return {
        "date": now.date().isoformat(),
        "day": now.strftime("%A"),
        "timezone": str(now.tzinfo)
    }

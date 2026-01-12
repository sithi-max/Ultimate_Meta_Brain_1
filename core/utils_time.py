from __future__ import annotations

import datetime as dt
from typing import Optional


def get_current_utc() -> dt.datetime:
    return dt.datetime.utcnow().replace(tzinfo=dt.timezone.utc)


def epoch_to_datetime(epoch: float, tz: Optional[dt.tzinfo] = dt.timezone.utc) -> dt.datetime:
    return dt.datetime.fromtimestamp(epoch, tz=tz)


def to_epoch(dt_obj: dt.datetime) -> float:
    return dt_obj.timestamp()

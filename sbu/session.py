"""
Session time budget
===================

A Kaggle session is killed at 12 h, and the output of a killed version can
be lost. The Kaggle setup cell sets SBU_STOP_AT (a Unix time, before the
limit): generation then starts no new batch and training stops after its
next checkpoint, everything done so far is saved, and SessionTimeUp ends
the notebook. The next version resumes from this one's output. Unset (the
local smoke test), nothing ever stops.
"""

import os
import time


class SessionTimeUp(RuntimeError):
    """The session's time budget (SBU_STOP_AT) is used up; work is saved."""


def time_up() -> bool:
    stop_at = os.environ.get("SBU_STOP_AT")
    return stop_at is not None and time.time() >= float(stop_at)


def stop_message() -> str:
    return (
        "Session time budget reached (SBU_STOP_AT): everything done so far is "
        "saved. Resume from this version's output (RESUME_FROM)."
    )

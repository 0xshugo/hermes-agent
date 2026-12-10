"""Validation of per-fire model limits in authored cron job definitions."""

from functools import partial


def _normalize_limit(value, *, field: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer or empty to clear.")
    return value


JOB_LIMIT_NORMALIZERS = {
    field: partial(_normalize_limit, field=field) for field in ("max_turns", "max_tokens")
}


def normalized_job_limits(job: dict) -> dict[str, int]:
    return {
        field: limit
        for field, normalize in JOB_LIMIT_NORMALIZERS.items()
        if (limit := normalize(job.get(field))) is not None
    }

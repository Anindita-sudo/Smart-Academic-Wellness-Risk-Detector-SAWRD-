"""SAWRD — Smart Academic + Wellness Risk Detector

A lightweight, privacy-preserving student stability scoring engine.

- Inputs: courses, assignments/deadlines, sleep, work shifts, stress, exams, time availability
- Outputs:
  - Stability Score (0–100, higher = better)
  - Risk Index (0–100, higher = worse)
  - Risk classification (Low/Medium/High/Critical)
  - Supportive suggestions + an optional alternate schedule

Run:
  python3 sawrd.py --input example_input.json
  python3 sawrd.py --interactive

Notes on privacy:
- This tool does not persist raw student data.
- By default it masks course + assignment labels in output.
  Use --reveal to show original labels.

Only Python stdlib required.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


DATE_FMT_HINT = "YYYY-MM-DD"


def _parse_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"Invalid date '{value}'. Expected ISO date {DATE_FMT_HINT}.") from e


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _sha1_short(text: str, n: int = 8) -> str:
    # Short, stable label. Not cryptographic privacy on its own, but avoids printing raw text.
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:n]


@dataclass(frozen=True)
class Course:
    id: str
    credits: Optional[float] = None


@dataclass(frozen=True)
class Assignment:
    course_id: str
    title: str
    due: dt.date
    estimated_hours: float


@dataclass(frozen=True)
class Exam:
    course_id: str
    date: dt.date
    estimated_study_hours: float = 0.0


@dataclass(frozen=True)
class SleepEntry:
    date: dt.date
    hours: float


@dataclass(frozen=True)
class WorkShift:
    date: dt.date
    hours: float


@dataclass(frozen=True)
class StressEntry:
    date: dt.date
    level: int  # 1–5


@dataclass(frozen=True)
class TimeAvailability:
    hours_per_week: float
    days_per_week: int = 7

    def hours_per_day(self) -> float:
        days = max(1, int(self.days_per_week))
        return float(self.hours_per_week) / days


@dataclass(frozen=True)
class SAWRDInput:
    today: dt.date
    courses: List[Course]
    assignments: List[Assignment]
    exams: List[Exam]
    sleep_log: List[SleepEntry]
    work_shifts: List[WorkShift]
    stress_log: List[StressEntry]
    time_availability: TimeAvailability


@dataclass(frozen=True)
class ScoreBreakdown:
    sleep_risk: float
    stress_risk: float
    workload_risk: float
    deadline_cluster_risk: float
    exam_risk: float


@dataclass(frozen=True)
class SAWRDOutput:
    stability_score: int
    risk_index: int
    risk_classification: str
    score_breakdown: ScoreBreakdown
    privacy_mode: bool
    suggestions: List[str]
    alternate_schedule: List[Dict[str, Any]]


def load_input_from_dict(data: Dict[str, Any]) -> SAWRDInput:
    today = _parse_date(data.get("today") or dt.date.today().isoformat())

    courses = [
        Course(id=str(c.get("id")), credits=(float(c["credits"]) if "credits" in c and c["credits"] is not None else None))
        for c in (data.get("courses") or [])
    ]

    assignments = [
        Assignment(
            course_id=str(a.get("course_id") or a.get("course") or ""),
            title=str(a.get("title") or ""),
            due=_parse_date(str(a.get("due"))),
            estimated_hours=float(a.get("estimated_hours") or a.get("hours") or 0.0),
        )
        for a in (data.get("assignments") or [])
    ]

    exams = [
        Exam(
            course_id=str(e.get("course_id") or e.get("course") or ""),
            date=_parse_date(str(e.get("date"))),
            estimated_study_hours=float(e.get("estimated_study_hours") or e.get("study_hours") or 0.0),
        )
        for e in (data.get("exams") or [])
    ]

    sleep_log = [
        SleepEntry(date=_parse_date(str(s.get("date"))), hours=float(s.get("hours") or 0.0))
        for s in (data.get("sleep_log") or [])
    ]

    work_shifts = [
        WorkShift(date=_parse_date(str(w.get("date"))), hours=float(w.get("hours") or 0.0))
        for w in (data.get("work_shifts") or [])
    ]

    stress_log = [
        StressEntry(date=_parse_date(str(t.get("date"))), level=int(t.get("level") or 0))
        for t in (data.get("stress_log") or [])
    ]

    ta = data.get("time_availability") or {}
    time_availability = TimeAvailability(
        hours_per_week=float(ta.get("hours_per_week") or ta.get("hours") or 0.0),
        days_per_week=int(ta.get("days_per_week") or 7),
    )

    return SAWRDInput(
        today=today,
        courses=courses,
        assignments=assignments,
        exams=exams,
        sleep_log=sleep_log,
        work_shifts=work_shifts,
        stress_log=stress_log,
        time_availability=time_availability,
    )


def _ewma(values: List[Tuple[dt.date, float]], half_life_days: float, today: dt.date) -> Optional[float]:
    """Exponentially-weighted moving average by recency."""
    if not values:
        return None

    # Weight: 0.5 ** (age / half_life)
    weights = []
    weighted = []
    for d, v in values:
        age = (today - d).days
        if age < 0:
            continue
        w = 0.5 ** (age / max(0.01, half_life_days))
        weights.append(w)
        weighted.append(w * v)

    if not weights:
        return None
    return sum(weighted) / sum(weights)


def _sum_in_window(items: Iterable[Tuple[dt.date, float]], start: dt.date, end_inclusive: dt.date) -> float:
    total = 0.0
    for d, v in items:
        if start <= d <= end_inclusive:
            total += float(v)
    return total


def _count_in_window(dates: Iterable[dt.date], start: dt.date, end_inclusive: dt.date) -> int:
    return sum(1 for d in dates if start <= d <= end_inclusive)


def _deadline_cluster_score(due_dates: List[dt.date], today: dt.date, horizon_days: int = 10, window_days: int = 3) -> Tuple[float, int]:
    """Returns (risk_points 0..15, max_cluster_count)."""
    if not due_dates:
        return 0.0, 0

    start = today
    end = today + dt.timedelta(days=horizon_days)
    due = sorted([d for d in due_dates if start <= d <= end])
    if not due:
        return 0.0, 0

    # Sliding window count.
    max_cluster = 0
    j = 0
    for i in range(len(due)):
        while j < len(due) and (due[j] - due[i]).days <= window_days:
            j += 1
        max_cluster = max(max_cluster, j - i)

    # Map cluster size to risk: 1->0, 2->4, 3->8, 4->12, 5+->15
    if max_cluster <= 1:
        risk = 0.0
    elif max_cluster == 2:
        risk = 4.0
    elif max_cluster == 3:
        risk = 8.0
    elif max_cluster == 4:
        risk = 12.0
    else:
        risk = 15.0
    return risk, max_cluster


def _workload_risk_from_ratio(ratio: float) -> float:
    """Maps demand/capacity ratio to 0..30 risk points."""
    r = max(0.0, ratio)
    if r <= 0.60:
        return 0.0
    if r <= 1.00:
        # 0.60..1.00 -> 0..15
        return 15.0 * (r - 0.60) / 0.40
    if r <= 1.40:
        # 1.00..1.40 -> 15..25
        return 15.0 + 10.0 * (r - 1.00) / 0.40
    # 1.40+ -> 25..30 (asymptote)
    return 25.0 + 5.0 * (1.0 - math.exp(-(r - 1.40)))


def _sleep_risk(avg_sleep_hours: Optional[float], target: float = 8.0) -> float:
    """0..25 risk points."""
    if avg_sleep_hours is None:
        # Unknown sleep: mild penalty (encourages logging) but not alarmist.
        return 6.0
    deficit = max(0.0, target - avg_sleep_hours)
    # Up to 3h deficit -> 0..25 roughly
    return _clamp((deficit / 3.0) * 25.0, 0.0, 25.0)


def _stress_risk(avg_stress: Optional[float]) -> float:
    """Stress is 1..5; map to 0..25 risk points."""
    if avg_stress is None:
        return 6.0
    s = _clamp(avg_stress, 1.0, 5.0)
    return (s - 1.0) / 4.0 * 25.0


def _exam_risk(exams: List[Exam], today: dt.date, horizon_days: int = 14) -> float:
    """0..10 risk points based on count + proximity."""
    start = today
    end = today + dt.timedelta(days=horizon_days)
    upcoming = [e for e in exams if start <= e.date <= end]
    if not upcoming:
        return 0.0

    # Count contribution.
    count_points = _clamp(len(upcoming) * 2.0, 0.0, 6.0)

    # Proximity contribution: exam within 3 days is more stressful.
    prox_points = 0.0
    for e in upcoming:
        days = max(0, (e.date - today).days)
        if days <= 3:
            prox_points = max(prox_points, 4.0)
        elif days <= 7:
            prox_points = max(prox_points, 2.0)
        else:
            prox_points = max(prox_points, 1.0)

    return _clamp(count_points + prox_points, 0.0, 10.0)


def _label_map(input_data: SAWRDInput) -> Dict[str, str]:
    """Returns mapping from raw label -> masked label."""
    mapping: Dict[str, str] = {}

    for c in input_data.courses:
        if c.id:
            mapping[c.id] = f"COURSE-{_sha1_short(c.id)}"

    for a in input_data.assignments:
        raw = f"{a.course_id}:{a.title}"
        if raw.strip(":"):
            mapping[raw] = f"ASSIGN-{_sha1_short(raw)}"

    for e in input_data.exams:
        raw = f"{e.course_id}:EXAM:{e.date.isoformat()}"
        mapping[raw] = f"EXAM-{_sha1_short(raw)}"

    return mapping


def _mask_assignment(a: Assignment, mapping: Dict[str, str], reveal: bool) -> str:
    if reveal:
        base = a.title or "(untitled assignment)"
        if a.course_id:
            return f"{a.course_id} · {base}"
        return base
    raw = f"{a.course_id}:{a.title}"
    return mapping.get(raw, f"ASSIGN-{_sha1_short(raw)}")


def _build_alternate_schedule(
    input_data: SAWRDInput,
    reveal: bool,
    mapping: Dict[str, str],
    horizon_days: int = 10,
) -> List[Dict[str, Any]]:
    """A simple schedule: spread estimated hours evenly until due date."""
    today = input_data.today
    end = today + dt.timedelta(days=horizon_days)

    # Only schedule assignments within horizon (or already overdue).
    items = [a for a in input_data.assignments if a.due <= end]
    if not items:
        return []

    hours_per_day_capacity = max(0.0, input_data.time_availability.hours_per_day())

    # Aggregate work shifts by date to reduce available time.
    shift_by_day: Dict[dt.date, float] = {}
    for w in input_data.work_shifts:
        shift_by_day[w.date] = shift_by_day.get(w.date, 0.0) + max(0.0, w.hours)

    plan: List[Dict[str, Any]] = []

    for a in sorted(items, key=lambda x: (x.due, -x.estimated_hours)):
        label = _mask_assignment(a, mapping, reveal=reveal)
        hours = max(0.0, float(a.estimated_hours))
        if hours <= 0:
            continue

        # Allocate across days from today..due-1 (or today only if due today/past).
        start_day = today
        last_work_day = min(a.due, end)
        if last_work_day <= start_day:
            candidate_days = [start_day]
        else:
            candidate_days = [start_day + dt.timedelta(days=i) for i in range((last_work_day - start_day).days)]
            if not candidate_days:
                candidate_days = [start_day]

        # Per-day allocation is even, but respects capacity after shifts.
        remaining = hours
        # First pass: compute total free hours across candidate days.
        free_by_day: Dict[dt.date, float] = {}
        total_free = 0.0
        for d in candidate_days:
            free = max(0.0, hours_per_day_capacity - shift_by_day.get(d, 0.0))
            free_by_day[d] = free
            total_free += free

        if total_free <= 0:
            # No time available; still provide a "warning" entry.
            plan.append(
                {
                    "date": today.isoformat(),
                    "task": label,
                    "hours": round(hours, 2),
                    "note": "No free time detected; consider reducing commitments or renegotiating deadlines.",
                }
            )
            continue

        # Allocate proportionally to free time.
        for d in candidate_days:
            if remaining <= 0:
                break
            free = free_by_day[d]
            if free <= 0:
                continue
            alloc = min(remaining, hours * (free / total_free))
            alloc = min(alloc, free)
            if alloc <= 0:
                continue
            plan.append({"date": d.isoformat(), "task": label, "hours": round(alloc, 2)})
            remaining -= alloc

        if remaining > 0.01:
            # Spill to the earliest day with any free time.
            d0 = max(candidate_days, key=lambda d: free_by_day.get(d, 0.0))
            plan.append(
                {
                    "date": d0.isoformat(),
                    "task": label,
                    "hours": round(remaining, 2),
                    "note": "Overflow: plan is over capacity; reduce scope or add time.",
                }
            )

    # Merge same-day tasks by summing hours (keeps output compact).
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in plan:
        key = (row["date"], row["task"])
        if key not in merged:
            merged[key] = dict(row)
        else:
            merged[key]["hours"] = round(float(merged[key]["hours"]) + float(row.get("hours") or 0.0), 2)
            # Preserve note if any.
            if "note" in row and "note" not in merged[key]:
                merged[key]["note"] = row["note"]

    return sorted(merged.values(), key=lambda r: (r["date"], r["task"]))


def score(input_data: SAWRDInput, *, reveal: bool = False) -> SAWRDOutput:
    today = input_data.today
    mapping = _label_map(input_data)

    # Time-series features (privacy-preserving: only aggregate).
    sleep_values = [(s.date, float(s.hours)) for s in input_data.sleep_log]
    stress_values = [(t.date, float(t.level)) for t in input_data.stress_log]

    avg_sleep = _ewma(sleep_values, half_life_days=7.0, today=today)
    avg_stress = _ewma(stress_values, half_life_days=10.0, today=today)

    # Demand estimates in next 14 days.
    horizon = 14
    start = today
    end = today + dt.timedelta(days=horizon)

    assignment_hours_14 = 0.0
    due_dates: List[dt.date] = []
    for a in input_data.assignments:
        if a.due < today:
            # Overdue: treat as near-term demand.
            assignment_hours_14 += max(0.0, a.estimated_hours)
            due_dates.append(today)
        elif start <= a.due <= end:
            assignment_hours_14 += max(0.0, a.estimated_hours)
            due_dates.append(a.due)

    exam_study_14 = 0.0
    exam_dates: List[dt.date] = []
    for e in input_data.exams:
        if start <= e.date <= end:
            exam_study_14 += max(0.0, e.estimated_study_hours)
            exam_dates.append(e.date)

    work_hours_14 = _sum_in_window(((w.date, w.hours) for w in input_data.work_shifts), start, end)

    capacity_14 = max(0.0, input_data.time_availability.hours_per_week) * (horizon / 7.0)
    demand_14 = assignment_hours_14 + exam_study_14 + work_hours_14
    ratio = demand_14 / capacity_14 if capacity_14 > 0 else float("inf")

    # Risk components.
    sleep_risk = _sleep_risk(avg_sleep)
    stress_risk = _stress_risk(avg_stress)
    workload_risk = _clamp(_workload_risk_from_ratio(ratio), 0.0, 30.0)
    deadline_cluster_risk, max_cluster = _deadline_cluster_score(due_dates + exam_dates, today=today)
    exam_risk = _exam_risk(input_data.exams, today=today)

    raw_risk = sleep_risk + stress_risk + workload_risk + deadline_cluster_risk + exam_risk
    risk_index = int(round(_clamp(raw_risk, 0.0, 100.0)))
    stability = int(round(_clamp(100.0 - risk_index, 0.0, 100.0)))

    if risk_index < 30:
        risk_class = "Low Risk"
    elif risk_index < 55:
        risk_class = "Medium Risk"
    elif risk_index < 70:
        risk_class = "High Risk"
    else:
        risk_class = "Critical"

    suggestions: List[str] = []

    # Supportive, humane tone. Focus on agency and small next steps.
    if risk_index < 30:
        suggestions.append(
            "You look stable right now. Keep doing what’s working—small, consistent progress beats last-minute sprints."
        )
    elif risk_index < 55:
        suggestions.append(
            "You’re entering a busier window. A short planning reset today can prevent a crunch week from turning into a burnout week."
        )
    elif risk_index < 70:
        suggestions.append(
            "Your load is trending heavy. Let’s prioritize and protect recovery time so this doesn’t snowball."
        )
    else:
        suggestions.append(
            "Burnout warning: your current plan is over-compressed. The goal now is damage control—reduce load, redistribute tasks, and protect sleep."
        )

    # Workload ratio messaging.
    if math.isfinite(ratio):
        if ratio > 1.2:
            suggestions.append(
                f"Your next-2-weeks demand is about {ratio:.1f}× your available time. Consider cutting scope, asking for an extension, or shifting low-stakes tasks."  # noqa: E501
            )
        elif ratio > 1.0:
            suggestions.append(
                f"You’re slightly over capacity (~{ratio:.1f}×). Small changes (earlier starts, shorter shifts, tighter task scope) will help a lot."
            )
    else:
        suggestions.append(
            "Time availability is set to 0, so the system can’t estimate capacity. Add your weekly available hours to get a realistic score."
        )

    # Cluster messaging.
    if max_cluster >= 3:
        suggestions.append(
            "Deadlines are clustering. Spread work earlier in the week (even 30–60 minutes/day) to avoid a single high-stress pile-up."
        )

    # Sleep messaging.
    if avg_sleep is not None and avg_sleep < 7.0:
        suggestions.append(
            f"Your recent sleep trend is ~{avg_sleep:.1f}h/night. If you can, aim for 7–9h for a few nights—sleep is a performance multiplier, not a luxury."  # noqa: E501
        )

    # Stress messaging.
    if avg_stress is not None and avg_stress >= 4.0:
        suggestions.append(
            "Stress is running high. Try a short decompression ritual (walk + water + 10-minute reset) before starting the next task."
        )

    # Action trigger per spec: when risk > 70 suggest workload reshuffle.
    if risk_index > 70:
        suggestions.append(
            "Reshuffle suggestion: pick the top 1–2 highest-impact tasks due soon, postpone/trim the rest, and notify stakeholders early (professor/TA/supervisor)."
        )

    # If assignments cluster, generate alternate scheduling.
    alternate_schedule = []
    if max_cluster >= 2 or risk_index >= 55:
        alternate_schedule = _build_alternate_schedule(input_data, reveal=reveal, mapping=mapping)
        if alternate_schedule:
            suggestions.append(
                "I generated an alternate schedule that spreads work across available days. Use it as a starting point—adjust to match your energy and class times."
            )

    # If sleep below threshold, give health recommendations.
    if avg_sleep is None:
        suggestions.append(
            "If you’re open to it, log sleep for a week. Even rough estimates help the score become more personalized."  # noqa: E501
        )

    breakdown = ScoreBreakdown(
        sleep_risk=round(sleep_risk, 2),
        stress_risk=round(stress_risk, 2),
        workload_risk=round(workload_risk, 2),
        deadline_cluster_risk=round(deadline_cluster_risk, 2),
        exam_risk=round(exam_risk, 2),
    )

    return SAWRDOutput(
        stability_score=stability,
        risk_index=risk_index,
        risk_classification=risk_class,
        score_breakdown=breakdown,
        privacy_mode=(not reveal),
        suggestions=suggestions,
        alternate_schedule=alternate_schedule,
    )


def _interactive_input() -> SAWRDInput:
    today = dt.date.today()
    print("SAWRD interactive mode (press Enter for defaults).")
    today_raw = input(f"Today [{today.isoformat()}]: ").strip() or today.isoformat()
    today = _parse_date(today_raw)

    hours_per_week = float(input("Time available per week (hours) [30]: ").strip() or "30")
    days_per_week = int(input("Days available per week [7]: ").strip() or "7")

    stress_level = int(input("Current stress level 1-5 [3]: ").strip() or "3")
    sleep_last_n = float(input("Last night sleep hours [7.5]: ").strip() or "7.5")

    num_assignments = int(input("# upcoming assignments to enter [2]: ").strip() or "2")
    assignments: List[Assignment] = []
    for i in range(num_assignments):
        print(f"Assignment {i+1}:")
        course_id = input("  course id (e.g., CS101) [GEN]: ").strip() or "GEN"
        title = input("  title [Assignment]: ").strip() or "Assignment"
        due = _parse_date(input(f"  due date ({DATE_FMT_HINT}) [{today.isoformat()}]: ").strip() or today.isoformat())
        est = float(input("  estimated hours [3]: ").strip() or "3")
        assignments.append(Assignment(course_id=course_id, title=title, due=due, estimated_hours=est))

    num_exams = int(input("# upcoming exams to enter [0]: ").strip() or "0")
    exams: List[Exam] = []
    for i in range(num_exams):
        print(f"Exam {i+1}:")
        course_id = input("  course id (e.g., CS101) [GEN]: ").strip() or "GEN"
        date = _parse_date(input(f"  exam date ({DATE_FMT_HINT}) [{today.isoformat()}]: ").strip() or today.isoformat())
        study = float(input("  estimated study hours [4]: ").strip() or "4")
        exams.append(Exam(course_id=course_id, date=date, estimated_study_hours=study))

    num_shifts = int(input("# work shifts to enter [0]: ").strip() or "0")
    shifts: List[WorkShift] = []
    for i in range(num_shifts):
        print(f"Shift {i+1}:")
        date = _parse_date(input(f"  date ({DATE_FMT_HINT}) [{today.isoformat()}]: ").strip() or today.isoformat())
        hrs = float(input("  hours [4]: ").strip() or "4")
        shifts.append(WorkShift(date=date, hours=hrs))

    courses = []
    for a in assignments:
        if a.course_id and all(c.id != a.course_id for c in courses):
            courses.append(Course(id=a.course_id))

    return SAWRDInput(
        today=today,
        courses=courses,
        assignments=assignments,
        exams=exams,
        sleep_log=[SleepEntry(date=today, hours=sleep_last_n)],
        work_shifts=shifts,
        stress_log=[StressEntry(date=today, level=stress_level)],
        time_availability=TimeAvailability(hours_per_week=hours_per_week, days_per_week=days_per_week),
    )


def _output_as_dict(out: SAWRDOutput) -> Dict[str, Any]:
    return {
        "stability_score": out.stability_score,
        "risk_index": out.risk_index,
        "risk_classification": out.risk_classification,
        "privacy_mode": out.privacy_mode,
        "score_breakdown": dataclasses.asdict(out.score_breakdown),
        "suggestions": out.suggestions,
        "alternate_schedule": out.alternate_schedule,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="SAWRD: Smart Academic + Wellness Risk Detector")
    p.add_argument("--input", help="Path to JSON input")
    p.add_argument("--reveal", action="store_true", help="Reveal raw course/assignment labels in output")
    p.add_argument("--interactive", action="store_true", help="Enter data interactively")
    p.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    args = p.parse_args(argv)

    if args.interactive:
        inp = _interactive_input()
    else:
        if not args.input:
            p.error("Provide --input <file.json> or use --interactive")
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
        inp = load_input_from_dict(data)

    out = score(inp, reveal=bool(args.reveal))
    payload = _output_as_dict(out)

    if args.pretty:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(json.dumps(payload))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

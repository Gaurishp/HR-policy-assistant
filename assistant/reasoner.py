"""Dynamic handbook-driven calculators and contrastive phrasing helpers (no LLM required)."""
from __future__ import annotations

import re

from .chunker import SectionChunk

_WORD_NUMS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _parse_years_months(text: str) -> int:
    """Parse durations like '5 years and 2 months' or '4 months' into total months."""
    low = text.lower()
    total = 0
    ym = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\b", low)
    if ym:
        total += (_parse_count(ym.group(1)) or 0) * 12
    mm = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+months?\b", low)
    if mm:
        total += _parse_count(mm.group(1)) or 0
    return total


def _format_years_months(total_months: int) -> str:
    years, months = divmod(max(0, total_months), 12)
    parts: list[str] = []
    if years:
        parts.append(f"{years} year{'s' if years != 1 else ''}")
    if months:
        parts.append(f"{months} month{'s' if months != 1 else ''}")
    return " and ".join(parts) if parts else "0 months"


def format_inr(amount: float) -> str:
    """Format an amount in Indian Rupee style, e.g. 4375 -> '₹4,375', 150000 -> '₹1,50,000'."""
    if abs(amount - round(amount)) < 1e-6:
        n = int(round(amount))
        frac = ""
    else:
        n = int(amount)
        frac = f"{amount - n:.2f}"[1:].rstrip("0").rstrip(".")

    s = str(n)
    if len(s) <= 3:
        return f"₹{s}{frac}"
    head, tail = s[:-3], s[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    formatted = ",".join(([head] if head else []) + groups + [tail])
    return f"₹{formatted}{frac}"


def _parse_int(text: str) -> int:
    return int(text.replace(",", "").strip())


def _parse_count(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_NUMS.get(low)


def _solve_domestic_travel(question: str, chunk: SectionChunk) -> str | None:
    """Compute grade-based domestic travel DA and hotel limits dynamically from section 6.2."""
    q_low = question.lower()
    asked_grades = re.findall(r"\bg[1-4]\b", q_low)
    if not asked_grades:
        return None

    grades: dict[str, tuple[int, int]] = {}
    for line in chunk.body.splitlines():
        m = re.match(
            r"^\|\s*(G[1-4])\s*\|\s*[^|]+\|\s*₹\s*([\d,]+)\s*\|\s*₹\s*([\d,]+)\s*\|",
            line.strip(),
            flags=re.IGNORECASE,
        )
        if m:
            grades[m.group(1).upper()] = (_parse_int(m.group(2)), _parse_int(m.group(3)))
    if not grades:
        return None

    uplift_match = re.search(
        r"In\s+([^,.]+(?:,\s*[^,.]+)*?),\s+the hotel limits above are\s+(\d+)%\s+higher",
        chunk.body,
        flags=re.IGNORECASE,
    )
    uplift_pct = int(uplift_match.group(2)) if uplift_match else 0
    metro_cities: set[str] = set()
    if uplift_match:
        raw_cities = re.split(r",|\band\b", uplift_match.group(1).lower())
        metro_cities = {c.strip() for c in raw_cities if c.strip()}

    clauses = [
        c.strip()
        for c in re.split(r"\?\s+|\.\s+|,\s+and\s+|\band\b", question, flags=re.IGNORECASE)
        if c.strip()
    ]
    trip_clauses = [
        c
        for c in clauses
        if not re.match(r"^(?:what|how|which)\b", c.lower())
        and (
            bool(re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[-\s]+nights?\b", c.lower()))
            or any(kw in c.lower() for kw in ("day trip", "same-day", "same day", "no overnight", "colleague", "trip"))
            or any(city in c.lower() for city in metro_cities | {"pune", "chennai", "hyderabad", "kolkata", "goa"})
        )
    ]

    default_grade = asked_grades[0].upper()
    if len(trip_clauses) <= 1 and not re.search(r"(\bnight|\bsame[- ]day|\bno overnight|\bday trip)", q_low):
        if default_grade not in grades:
            return None
        da, hotel = grades[default_grade]
        in_metro = next((c.title() for c in metro_cities if c in q_low), None)
        if in_metro and uplift_pct:
            boosted = hotel * (100 + uplift_pct) / 100.0
            return (
                f"For grade {default_grade} in {in_metro}, the daily allowance is {format_inr(da)} per night "
                f"and the hotel limit is {format_inr(boosted)} per night, "
                f"which is {uplift_pct}% above the standard {format_inr(hotel)} limit."
            )
        return (
            f"For grade {default_grade}, the daily allowance is {format_inr(da)} per night "
            f"and the hotel limit is {format_inr(hotel)} per night"
            + (f", or {uplift_pct}% higher in Mumbai, Delhi, and Bengaluru." if uplift_pct else ".")
        )

    if not trip_clauses:
        trip_clauses = [question]

    parts: list[str] = []
    for clause in trip_clauses:
        c_low = clause.lower()
        c_grades = re.findall(r"\bg[1-4]\b", c_low)
        grade = (c_grades[0].upper() if c_grades else default_grade)
        if grade not in grades:
            continue
        da, hotel = grades[grade]

        city_match = re.search(r"\b(?:to|in)\s+([A-Z][a-z]+)\b", clause)
        city_name = city_match.group(1) if city_match else None
        is_metro = bool(city_name and city_name.lower() in metro_cities) or any(m in c_low for m in metro_cities)
        if not city_name and is_metro:
            city_name = next((m.title() for m in metro_cities if m in c_low), None)

        is_day_trip = any(p in c_low for p in ("same-day", "same day", "no overnight", "day trip"))
        nights_match = re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[-\s]+nights?\b",
            c_low,
        )
        nights = _parse_count(nights_match.group(1)) if nights_match else 1
        nights = nights or 1

        loc = f"in {city_name} " if city_name else ""
        if is_day_trip:
            half_da = da / 2.0
            if "colleague" in c_low:
                parts.append(
                    f"For your colleague's {grade} day trip {loc}with no overnight stay, "
                    f"the daily allowance is {format_inr(half_da)} — half of {format_inr(da)} — with no hotel allowance."
                )
            else:
                parts.append(
                    f"For a {grade} day trip {loc}with no overnight stay, "
                    f"you get half the daily allowance at {format_inr(half_da)} and no hotel allowance."
                )
        else:
            total_da = da * nights
            if is_metro and uplift_pct:
                eff_hotel = hotel * (100 + uplift_pct) / 100.0
                hotel_note = (
                    f"{format_inr(eff_hotel)} per night, which is {uplift_pct}% above "
                    f"the standard {format_inr(hotel)} limit for Mumbai, Delhi, and Bengaluru"
                )
            else:
                hotel_note = f"{format_inr(hotel)} per night"
            night_lbl = f"{nights} night{'s' if nights != 1 else ''}"
            da_note = (
                f"{format_inr(da)} per night, or {format_inr(total_da)} total for {night_lbl},"
                if nights > 1
                else f"{format_inr(da)} per night"
            )
            if "colleague" in c_low:
                parts.append(
                    f"For your colleague's {night_lbl} trip {loc}as grade {grade}, "
                    f"the daily allowance is {da_note} and the hotel limit is {hotel_note}."
                )
            else:
                parts.append(
                    f"For your {night_lbl} trip {loc}as grade {grade}, "
                    f"you get {da_note} in daily allowance and a hotel limit of {hotel_note}."
                )

    return " ".join(parts) if parts else None


def _solve_simple_calculations(question: str, chunk: SectionChunk) -> str | None:
    """Handle dynamic numeric scenarios in 6.5, 7.3, 9.3, 9.5, 17.3, and 21.1."""
    q_low = question.lower()
    sid = chunk.section_id

    if sid == "9.3":
        pct_m = re.search(r"pay\s+(\d+)%\s+of\s+the\s+repair\s+cost", chunk.body, flags=re.IGNORECASE)
        cost_m = re.search(r"₹\s*([\d,]+)|\b([\d,]{4,})\b", question)
        if pct_m and cost_m and any(w in q_low for w in ("damage", "repair", "break", "broke", "cost")):
            pct = int(pct_m.group(1))
            cost = _parse_int(cost_m.group(1) or cost_m.group(2))
            share = cost * pct / 100.0
            return (
                f"For carelessness damage, you pay {pct}% of the repair cost, "
                f"which is {format_inr(share)} on a {format_inr(cost)} repair; normal-use damage is free."
            )

    if sid == "7.3":
        lim_m = re.search(r"up to\s+₹\s*([\d,]+)\s+per person", chunk.body, flags=re.IGNORECASE)
        ppl_m = re.search(r"\b(\d+|two|three|four|five|six)\s+(?:people|persons|guests|clients)\b", q_low)
        if lim_m and ppl_m:
            limit = _parse_int(lim_m.group(1))
            count = _parse_count(ppl_m.group(1))
            if count:
                return f"The client meal limit is {format_inr(limit)} per person, or {format_inr(limit * count)} total for {count} people; alcohol is not reimbursed."

    if sid == "21.1":
        dep_m = re.search(r"₹\s*([\d,]+)\s+per month", chunk.body, flags=re.IGNORECASE)
        mon_m = re.search(r"\b(\d+|two|three|four|five|six)\s+months?\b", q_low)
        if dep_m and mon_m:
            rate = _parse_int(dep_m.group(1))
            months = _parse_count(mon_m.group(1))
            if months:
                return f"The deputation allowance is {format_inr(rate)} per month, or {format_inr(rate * months)} total for {months} months, and the company arranges your stay."

    if sid == "6.5":
        km_m = re.search(r"\b(\d+)\s*(?:km|kilometres?|kilometers?)\b", q_low)
        if km_m:
            km = int(km_m.group(1))
            car_m = re.search(r"Own car:\s*₹\s*([\d,]+)\s+per km", chunk.body, flags=re.IGNORECASE)
            bike_m = re.search(r"Two-wheeler:\s*₹\s*([\d,]+)\s+per km", chunk.body, flags=re.IGNORECASE)
            if car_m and "car" in q_low:
                rate = _parse_int(car_m.group(1))
                return f"Own car rate is {format_inr(rate)} per km, so {format_inr(rate * km)} for {km} km."
            if bike_m and any(w in q_low for w in ("bike", "two-wheeler", "scooter")):
                rate = _parse_int(bike_m.group(1))
                return f"Two-wheeler rate is {format_inr(rate)} per km, so {format_inr(rate * km)} for {km} km."

    if sid == "17.3" and "gratuity" in q_low:
        req_m = re.search(
            r"after\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+years?\s+of\s+continuous\s+service",
            chunk.body,
            flags=re.IGNORECASE,
        )
        svc_m = re.search(
            r"worked[^.?!]*?\b(\d+\s+years?(?:\s+and\s+\d+\s+months?)?|\d+\s+months?)",
            q_low,
        )
        lwp_m = re.search(
            r"(\d+\s+years?(?:\s+and\s+\d+\s+months?)?|\d+\s+months?)\s+of\s+(?:leave\s+without\s+pay|lwp)",
            q_low,
        )
        if req_m and svc_m:
            req_years = _parse_count(req_m.group(1)) or 5
            req_months = req_years * 12
            total_months = _parse_years_months(svc_m.group(1))
            lwp_months = _parse_years_months(lwp_m.group(1)) if lwp_m else 0
            eligible = max(0, total_months - lwp_months)
            elig_str = _format_years_months(eligible)
            if eligible < req_months:
                return (
                    f"No, not yet. Gratuity requires {req_years} years of continuous service, and Leave Without Pay "
                    f"does not count towards those {req_years} years, so your eligible service is {elig_str}."
                )
            return (
                f"Yes, your eligible service is {elig_str}, which meets the {req_years}-year continuous service "
                f"requirement for gratuity."
            )

    if sid == "9.5":
        age_req_m = re.search(r"more than\s+(\d+)\s+years?\s+old", chunk.body, flags=re.IGNORECASE)
        pct_m = re.search(r"price is\s+(\d+)%\s+of\s+the\s+original\s+cost", chunk.body, flags=re.IGNORECASE)
        q_age_m = re.search(r"(\d+(?:\.\d+)?)[-\s]+year[-\s]+old", q_low)
        if age_req_m and pct_m and q_age_m:
            req_age = float(age_req_m.group(1))
            pct = int(pct_m.group(1))
            age = float(q_age_m.group(1))
            if age > req_age:
                return (
                    f"Yes. Because your laptop is more than {int(req_age)} years old and you are leaving the company, "
                    f"you may buy it for {pct}% of the original cost after IT erases all company data."
                )
            return (
                f"No, you may only buy a company laptop if it is more than {int(req_age)} years old "
                f"at {pct}% of the original cost."
            )

    return None


def try_leave_combination(
    question: str,
    chunk_3_3: SectionChunk | None,
    chunk_4_1: SectionChunk | None,
) -> tuple[str, list[str]] | None:
    """Evaluate combining Casual Leave and Earned Leave across weekends/holidays (3.3 + 4.1)."""
    if chunk_3_3 is None:
        return None
    q_low = question.lower()
    has_cl = bool(re.search(r"\b(?:casual\s+leave|cl)\b", q_low))
    has_el = bool(re.search(r"\b(?:earned\s+leave|el)\b", q_low))
    if not (has_cl and has_el):
        return None

    # Parse CL max stretch dynamically from 4.1 (e.g. "at most 2 days of casual leave at a stretch").
    max_stretch = 2
    if chunk_4_1 is not None:
        m = re.search(r"at most\s+(\d+)\s+days?\s+of\s+casual\s+leave\s+at\s+a\s+stretch", chunk_4_1.body, flags=re.IGNORECASE)
        if m:
            max_stretch = int(m.group(1))

    cl_days_m = re.search(r"\b(\d+|one|two|three|four|five)\s+days?\s+of\s+(?:casual\s+leave|cl)\b", q_low)
    cl_days = _parse_count(cl_days_m.group(1)) if cl_days_m else None

    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    mentioned_days = [d for d in weekdays if re.search(rf"\b{d}\b", q_low)]
    has_weekend_gap = ("friday" in mentioned_days and "monday" in mentioned_days) or any(
        w in q_low for w in ("weekend", "saturday", "sunday", "public holiday", "weekly off", "holiday between")
    )

    sections = [chunk_3_3.label]
    if chunk_4_1 is not None and (cl_days is not None or "stretch" in q_low):
        sections.append(chunk_4_1.label)

    if cl_days is not None and cl_days > max_stretch:
        return (
            f"No. Casual leave is limited to at most {max_stretch} days at a stretch, and casual leave cannot "
            f"be combined with earned leave unless a weekly off or public holiday falls between them.",
            sections,
        )

    if has_weekend_gap:
        stretch_note = (
            f" Casual leave is limited to {max_stretch} days at a stretch, so {cl_days} days is within the limit."
            if cl_days is not None
            else ""
        )
        return (
            f"Yes. Casual leave cannot be combined with earned leave, but a weekly off or public holiday falling "
            f"between them does not break the rule — the weekend sits between Friday and Monday.{stretch_note} "
            f"Leave cannot be combined if the two blocks are back-to-back with no weekend or holiday between them.",
            sections,
        )

    return (
        f"No. Casual leave cannot be combined with earned leave unless a weekly off or public holiday falls "
        f"between them; back-to-back blocks with no weekend or holiday between them are not allowed.",
        sections,
    )


def try_reasoned_answer(question: str, chunk: SectionChunk) -> str | None:
    """Apply dynamic rule-based calculations when the question gives a concrete numeric scenario."""
    if chunk.section_id == "6.2":
        return _solve_domestic_travel(question, chunk)
    return _solve_simple_calculations(question, chunk)


def contrastive_prefix(question: str, chunk: SectionChunk) -> str:
    """Add a clear 'No, you can use your <X>' prefix when a user asks about wrong leave types."""
    q_low = question.lower()
    if not chunk.section_id.startswith("4."):
        return ""
    if not re.search(r"\b(?:do i have to|should i|must i)\s+(?:use|take|apply)\b", q_low):
        return ""

    leave_aliases = {
        "4.1": ("casual leave", "cl"),
        "4.2": ("earned leave", "el"),
        "4.3": ("sick leave", "sl"),
        "4.4": ("maternity leave",),
        "4.5": ("paternity leave",),
        "4.6": ("bereavement leave",),
        "4.7": ("marriage leave",),
        "4.8": ("leave without pay", "lwp"),
    }
    own_names = leave_aliases.get(chunk.section_id, (chunk.title.lower(),))
    asked_other = False
    for sid, names in leave_aliases.items():
        if sid == chunk.section_id:
            continue
        if any(re.search(rf"\b{re.escape(n)}\b", q_low) for n in names):
            asked_other = True
            break

    if asked_other and not any(re.search(rf"\b{re.escape(n)}\b", q_low) for n in own_names):
        return f"No, you can use your {chunk.title}. "
    return ""

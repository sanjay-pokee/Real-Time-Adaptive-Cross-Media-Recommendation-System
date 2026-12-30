"""Turn the ratings of the world's film and TV boards into one minimum age.

``scripts.fetch_tmdb_age_ratings`` stores what every board said about a title, as
"DE=16|FR=12|GB=18". Codes with a number say the age themselves; the rest are listed per
country. A code that is not understood is ignored, never read as harmless.
"""

from __future__ import annotations

import re

# Codes without the age in them.
_LETTERS: dict[str, dict[str, int]] = {
    "US": {"G": 0, "PG": 7, "PG-13": 13, "R": 18, "NC-17": 21, "X": 21,
           "TV-Y": 0, "TV-G": 0, "TV-Y7": 7, "TV-Y7-FV": 7, "TV-PG": 7, "TV-14": 13, "TV-MA": 18},
    "GB": {"U": 0, "UC": 0, "PG": 7},
    "IE": {"G": 0, "PG": 7},
    "FR": {"U": 0, "TP": 0},
    "DE": {}, "SE": {"BTL": 0}, "DK": {"A": 0}, "NO": {"A": 0}, "FI": {"S": 0}, "NL": {"AL": 0}, "BE": {"AL": 0, "KT": 0, "KNT": 16},
    "AT": {"AA": 0}, "CZ": {"U": 0}, "HU": {"KN": 0, "X": 21}, "PL": {"AL": 0}, "SK": {"U": 0}, "IS": {"L": 0}, "LT": {"V": 0},
    "GR": {"K": 0, "Κ": 0}, "RO": {"A.G.": 0, "AG": 0, "AP": 7}, "PT": {"T": 0, "TODOS": 0, "P": 18},
    "ES": {"A": 0, "AI": 0, "APTA": 0, "TP": 0, "INFANTIL": 0, "X": 21}, "IT": {"T": 0, "BA": 7},
    "BR": {"L": 0, "AL": 0, "LIVRE": 0, "E LIVRE": 0, "ER": 0, "E L": 0},
    "AR": {"ATP": 0}, "CL": {"TE": 0}, "CO": {"T": 0, "TODOS": 0}, "PE": {"APT": 0},
    "MX": {"AA": 0, "A": 0, "B": 12, "C": 18, "D": 21},
    # Australia's M is advice for 15 and up, not a limit; its films are PG-13 ones.
    "AU": {"G": 0, "PG": 7, "M": 13, "P": 0, "C": 0, "RC": 21}, "NZ": {"G": 0, "PG": 7, "M": 13},
    "CA": {"G": 0, "C": 0, "PG": 7, "R": 18, "A": 18},
    "JP": {"G": 0}, "KR": {"ALL": 0, "전체관람가": 0, "청소년관람불가": 18}, "IN": {"U": 0, "UA": 12, "U/A": 12, "A": 18, "S": 18},
    "HK": {"I": 0, "IIA": 12, "IIB": 15, "III": 18}, "SG": {"G": 0, "PG": 7}, "MY": {"U": 0}, "PH": {"G": 0, "PG": 7, "SPG": 18, "X": 21},
    "TW": {"普遍級": 0, "保護級": 6, "限制級": 18}, "ID": {"SU": 0}, "ZA": {"A": 0, "PG": 7, "X": 21},
}
# Typed for countries whose own boards do not use them; only the strict one is worth believing.
_ANYWHERE = {"R": 18}
_NO_RATING = {"", "NR", "UR", "UNRATED", "NOT RATED", "EXEMPT", "E"}
_AGE = re.compile(r"(?<!\d)(\d{1,2})(?!\d)")


def board_age(country: str, rating: str) -> int | None:
    """The youngest viewer a board allows, or None when the code says nothing."""
    code = re.sub(r"\s+", " ", str(rating or "").strip().upper())
    if code in _NO_RATING:
        return None
    letters = {**_ANYWHERE, **_LETTERS.get(country, {})}
    for form in (code, code.replace(" ", "")):
        if form in letters:
            return letters[form]
    number = _AGE.search(code) if country != "US" else None  # every US code is listed
    if number is None or int(number.group(1)) > 21:
        return None
    return int(number.group(1))


def board_ages(ratings: str) -> dict[str, int]:
    """"DE=16|FR=12" -> {"DE": 16, "FR": 12}, without the codes that say nothing."""
    out = {}
    for part in str(ratings or "").split("|"):
        country, _, rating = part.partition("=")
        age = board_age(country, rating)
        if age is not None:
            out[country] = age
    return out


# A 15 from these boards goes to shows the US rates TV-14 about three times in four.
_TV_FIFTEEN_IS_TEEN = {"KR", "CZ", "RO", "MX"}
# Mild ratings from these two say little: 76% and 93% of US R-rated films get under 15 there.
_LENIENT = {"FR", "IT"}


def maturity_from_ratings(content_type: str, ratings: str) -> str:
    """The maturity level a film's or show's ratings amount to, or "" when they settle nothing.

    The US rating counts. Without one, the rule is the one that came closest to the US rating
    on titles that have both. Films: the British or Irish rating (they pass 2-3% of R-rated
    films below 15), else adult as soon as a third of the boards say 15 or more. Shows: adult
    when half of them do.

    TMDb's ratings of shows are typed in by volunteers. "Collateral" is TV-PG there and 15 to
    18 everywhere else, so a mild US rating of a show does not stand against the other boards.
    """
    ages = board_ages(ratings)
    us = ages.pop("US", None)
    others = _without_us(content_type, ages)
    if us is None or content_type == "show" and us <= 7 and others == "adult":
        return others
    return {0: "all_ages", 7: "child", 13: "teen", 18: "adult", 21: "restricted"}[us]


def _without_us(content_type: str, ages: dict[str, int]) -> str:
    if not ages:
        return ""
    near = ages.get("GB", ages.get("IE")) if content_type != "show" else None
    if near is not None:
        adult = near >= 15
    elif content_type == "show":
        adult = 2 * sum(age >= (16 if country in _TV_FIFTEEN_IS_TEEN else 15) for country, age in ages.items()) >= len(ages)
    else:
        adult = 3 * sum(age >= 15 for age in ages.values()) >= len(ages)
    if adult:
        return "adult"
    strict = [country for country in ages if country not in _LENIENT]
    if len(strict) >= 2 and max(ages.values()) <= 7:
        return "child"
    # One or two mild ratings are not enough to overrule what the title's own tags say.
    return "teen" if near is not None or len(strict) >= 3 else ""

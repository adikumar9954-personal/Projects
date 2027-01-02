"""Turn mechanical feature names into sentences a fan would understand."""
import re

import numpy as np

SHOT_NAMES = {"DUNK": "dunks", "Layup": "layups", "Hook": "hook shots", "Jump Shot": "jump shots"}
CONTEXT_NAMES = {"fastbreak": "on fast breaks", "2ndchance": "after offensive rebounds",
                 "fromturnover": "after turnovers", "inpenalty": "in the penalty",
                 "1freethrow": "with one free throw", "2freethrow": "with two free throws",
                 "3freethrow": "with three free throws", "defensivegoaltending": "counted for goaltending"}
TURNOVER_NAMES = {"bad pass": "bad-pass turnovers", "lost ball": "lost-ball turnovers", "offensive foul": "offensive-foul turnovers",
                  "out-of-bounds": "out-of-bounds turnovers", "traveling": "traveling violations", "backcourt": "backcourt violations"}


def describe_location(text, cell_feet):
    across, out = map(int, re.match(r"cell (\d+) across (-?\d+) out", text).groups())
    if across == 0 and out == 0:
        return "at the rim"
    distance = cell_feet * np.hypot(across, out)
    angle = np.degrees(np.arctan2(across, out))
    side = "straight on" if angle < 15 else "from the upper wing" if angle < 45 else "from the lower wing" if angle <= 65 else "from the corner" if distance >= 20 else "along the baseline"
    return f"about {distance:.0f} feet out, {side}"


def _shot(parts, cell_feet):
    value, kind, *rest = parts if len(parts) > 1 else (parts[0], "")
    words, tail = [], []
    for item in rest:
        if item.startswith("cell"):
            tail.append(describe_location(item, cell_feet))
        elif all(piece in CONTEXT_NAMES for piece in item.split("+")):
            tail.append(" and ".join(CONTEXT_NAMES[piece] for piece in item.split("+")))
        else:
            words.append(item)
    name = "threes" if value == "3pt" else SHOT_NAMES.get(kind, "two-point shots")
    if value == "2pt" and kind == "Jump Shot":
        name = "two-point jump shots"
    if not words and value == "3pt" and len(parts) > 1:
        name = "set threes"
    text = " ".join(words + [name])
    return text + (" " + ", ".join(tail) if tail else "")


def describe_event(name, cell_feet):
    role, *parts = name.split(" | ")
    if parts[-1:] in (["made"], ["missed"]):
        return f"{parts[-1]} {describe_event(' | '.join([role] + parts[:-1]), cell_feet)}"
    if role == "shoots_free_throw":
        trip = [part for part in parts[1:] if part != "technical"]
        return ("technical " if "technical" in parts else "") + "free throws" + (f" ({', '.join(trip)})" if trip else "")
    if role == "is_blocked":
        return "own " + _shot(parts, cell_feet) + " that were blocked"
    if role == "rebounds_own_miss":
        kind, *missed = parts
        return "rebounds of their own missed " + (_shot(missed, cell_feet) if missed else "shots")
    if role == "shoots":
        return _shot(parts, cell_feet)
    if role == "blocks":
        return "blocks of " + _shot(parts, cell_feet)
    if role == "assists":
        return "assists on " + _shot(parts, cell_feet)
    if role == "rebounds":
        kind, *missed = parts
        source = "free throws" if missed[:1] == ["freethrow"] else _shot(missed, cell_feet) if missed else "all misses"
        return f"{kind} rebounds of missed {source}"
    if role == "turns_over":
        return TURNOVER_NAMES.get(parts[-1], f"{parts[-1]} turnovers")
    if role == "steals":
        return f"steals from {TURNOVER_NAMES.get(parts[-1], parts[-1])}"
    if role in ("commits_foul", "draws_foul"):
        detail = [CONTEXT_NAMES.get(part, part) for part in parts[1:]]
        return ("fouls committed" if role == "commits_foul" else "fouls drawn") + f" ({', '.join(detail)})"
    return f"{parts[-1]} violations"


def describe_feature(name, cell_feet):
    group, item = name.split(": ", 1)
    if group == "guards players who":
        text = describe_event(item, cell_feet).replace("set threes", "threes")
        return f"guards opponents with many {text}"
    if group == "share of own makes that were assisted":
        return f"share of made {_shot(item.split(' | '), cell_feet).replace('set threes', 'threes')} that were assisted"
    if group == "opponents' results when guarded":
        result, value = item.split(" ")
        return f"opponents' {result} {'threes' if value == '3pt' else 'twos'} when guarded, against their usual"
    if group == "guarding pattern":
        return item
    return describe_event(item, cell_feet)

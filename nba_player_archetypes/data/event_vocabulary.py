"""Turn play-by-play rows into event words, mechanically."""
import numpy as np
import pandas as pd

from config import EXCLUDED_CONTEXT, RESULT_CONTEXT_TAGS
from data.results import ROLES_WITH_RESULTS, result_roles, split_by_result

SEPARATOR = " | "
SHOT_ACTIONS = ("2pt", "3pt")
MULTIWORD_SHOT_TERMS = {"finger roll": "finger-roll", "step back": "step-back"}


def context_label(qualifiers, context_tags):
    """Combine the used context tags of each row; refuse tags nobody has classified."""
    labels = {}
    for text in qualifiers.dropna().unique():
        tags = [tag.strip(" []'\"") for tag in str(text).split(",")]
        unknown = set(tags) - set(context_tags) - set(EXCLUDED_CONTEXT) - {""}
        if unknown:
            raise ValueError(f"unclassified context tags: {unknown}")
        labels[text] = "+".join(tag for tag in context_tags if tag in tags)
    return qualifiers.map(labels).fillna("")


def location_cell(x_legacy, y_legacy, cell_feet):
    """Square cells centred on the hoop. Left and right are mirrored."""
    sideways = np.rint(x_legacy.abs() / 10 / cell_feet)
    forward = np.rint(y_legacy / 10 / cell_feet)
    known = sideways.notna() & forward.notna()
    label = pd.Series("", index=x_legacy.index, dtype=object)
    label[known] = ("cell " + sideways[known].astype(int).astype(str) + " across "
                    + forward[known].astype(int).astype(str) + " out")
    return label


def add_shot_fields(events, definitions):
    shots = events[events.actionType.isin(SHOT_ACTIONS)].copy()
    descriptor = shots.descriptor.fillna("").astype(str)
    for phrase, joined in MULTIWORD_SHOT_TERMS.items():
        descriptor = descriptor.str.replace(phrase, joined)
    parts = descriptor.str.split(" ", n=2, expand=True).reindex(columns=[0, 1, 2]).fillna("")
    shots["descriptor_first"], shots["descriptor_second"], shots["descriptor_third"] = parts[0], parts[1], parts[2]
    shots["location"] = location_cell(shots.xLegacy, shots.yLegacy, definitions.location_cell_feet)
    shots["context"] = context_label(shots.qualifiers, definitions.context_tags)
    shots["subType"] = shots.subType.fillna("").astype(str)
    return shots


def _with_player(frame, player_column, role):
    out = frame[frame[player_column] > 0].copy()
    out["player_id"], out["role"] = out[player_column], role
    return out


def build_role_events(events, definitions):
    """One table per role: who did it, and the raw fields that will be crossed."""
    shots = add_shot_fields(events, definitions)
    roles = {
        "shoots": _with_player(shots, "personId", "shoots"),
        "blocks": _with_player(shots, "blockPersonId", "blocks"),
        "assists": _with_player(shots[shots.shotResult == "Made"], "assistPersonId", "assists"),
    }

    # Rebounds inherit the missed shot's type and place. Rebounds of one's own miss are
    # left out: they can exist only because that player's shot failed.
    keys = ["season", "gameId", "actionNumber"]
    missed = pd.concat([shots, events[events.actionType == "freethrow"]])
    missed = missed[keys + ["actionType", "subType", "location", "personId"]].drop_duplicates(keys)
    missed.loc[missed.actionType == "freethrow", "subType"] = ""
    missed = missed.rename(columns={"actionNumber": "shotActionNumber", "actionType": "missed_actionType",
                                    "subType": "missed_subType", "personId": "missed_by"})
    rebounds = events[(events.actionType == "rebound") & (events.personId > 0)]
    rebounds = rebounds.merge(missed, on=["season", "gameId", "shotActionNumber"], how="left")
    rebounds["context"] = ""
    own_rebounds = rebounds[rebounds.missed_by == rebounds.personId]
    rebounds = rebounds[rebounds.missed_by != rebounds.personId]
    roles["rebounds"] = _with_player(rebounds, "personId", "rebounds")

    fouls = events[events.actionType == "foul"].copy()
    foul_tags = definitions.context_tags
    if definitions.shuffle_results_seed is not None:      # the tags say whether the fouled shot went in
        foul_tags = tuple(tag for tag in foul_tags if tag not in RESULT_CONTEXT_TAGS)
    fouls["context"] = context_label(fouls.qualifiers, foul_tags)
    turnovers = events[events.actionType == "turnover"]
    roles.update({
        "turns_over": _with_player(turnovers, "personId", "turns_over"),
        "steals": _with_player(turnovers, "stealPersonId", "steals"),
        "commits_foul": _with_player(fouls, "personId", "commits_foul"),
        "draws_foul": _with_player(fouls, "foulDrawnPersonId", "draws_foul"),
        "violates": _with_player(events[events.actionType == "violation"], "personId", "violates"),
    })
    if definitions.include_results:
        roles.update(result_roles(shots, events, own_rebounds, _with_player, definitions.shuffle_results_seed))
    return roles


def nested_labels(role_events, fields, role):
    """Labels from general to specific; an empty field repeats its parent label."""
    label = pd.Series(role, index=role_events.index, dtype=object)
    levels = [label]
    for name in fields:
        value = role_events[name].fillna("").astype(str)
        label = label.where(value == "", label + SEPARATOR + value)
        levels.append(label)
    return pd.DataFrame({level: values.astype("category") for level, values in enumerate(levels)})


def back_off_rare(levels, minimum_events):
    """Give each row its most specific label that is common enough; drop the hopeless."""
    deepest = levels.shape[1] - 1
    current = levels[deepest].astype(object)
    for level in range(deepest - 1, -1, -1):
        counts = current.value_counts()
        rare = current.map(counts) < minimum_events
        current = current.where(~rare, levels[level].astype(object))
    counts = current.value_counts()
    return current.where(current.map(counts) >= minimum_events)


def make_rate_gaps(shots, words):
    """Make rate of each word minus what its shot type and distance alone predict."""
    made = (shots.shotResult == "Made").astype(float)
    distance_band = (shots.shotDistance.clip(0, 34) // 2).fillna(-1)
    expected = made.groupby([shots.actionType, shots.subType, distance_band]).transform("mean")
    table = pd.DataFrame({"word": words, "made": made, "expected": expected}).dropna(subset=["word"])
    table = table.groupby("word").agg(attempts=("made", "size"), make_rate=("made", "mean"),
                                      expected_make_rate=("expected", "mean"))
    table["make_rate_gap"] = table.make_rate - table.expected_make_rate
    return table


def remove_result_leaks(shots, levels, definitions, minimum_events):
    """Merge descriptors, then whole words, whose presence depends on the result."""
    levels = levels.copy()
    decisions = []
    first_descriptor_level = 3  # role, actionType, subType, then descriptors
    for level in range(first_descriptor_level + 2, first_descriptor_level - 1, -1):
        gaps = make_rate_gaps(shots, levels[level])
        parents = pd.Series(levels[level - 1].astype(object).values, index=levels[level].astype(object).values)
        parents = parents[~parents.index.duplicated()]
        for word, row in gaps.iterrows():
            if parents[word] != word and row.attempts >= 300 and abs(row.make_rate_gap) > definitions.maximum_make_rate_gap:
                decisions.append({"item": word, "action": f"merged into '{parents[word]}'", **row.to_dict()})
                prefix = levels[level].astype(object) == word
                for deeper in range(level, levels.shape[1]):
                    text = levels.loc[prefix, deeper].astype(object).str.replace(word, parents[word], n=1, regex=False)
                    column = levels[deeper].astype(object)
                    column[prefix] = text
                    levels[deeper] = column.astype("category")
    words = back_off_rare(levels, minimum_events)
    for _ in range(levels.shape[1]):
        gaps = make_rate_gaps(shots, words)
        flagged = gaps[gaps.make_rate_gap.abs() > definitions.maximum_make_rate_gap]
        changed = False
        for word, row in flagged.iterrows():
            rows = words == word
            depth = max(level for level in levels if (levels.loc[rows, level].astype(object) == word).any())
            shallower = [level for level in range(2, depth) if (levels.loc[rows, level].astype(object) != word).all()]
            if not shallower:
                continue
            words[rows] = levels.loc[rows, shallower[-1]].astype(object)
            decisions.append({"item": word, "action": "backed off one field", **row.to_dict()})
            changed = True
        if not changed:
            break
    final = make_rate_gaps(shots, words).reset_index().rename(columns={"word": "item"})
    final["action"] = "kept"
    return words, pd.DataFrame(decisions), final


def build_event_words(roles, definitions, season_count):
    """Return long event table (season, gameId, player_id, word) and the leakage record."""
    minimum_events = definitions.minimum_events_per_season * season_count
    tables, records = [], []
    for role, role_events in roles.items():
        role_events = role_events.reset_index(drop=True)
        levels = nested_labels(role_events, definitions.field_order[role], role)
        if role == "shoots":
            words, merged, kept = remove_result_leaks(role_events, levels, definitions, minimum_events)
            records += [merged, kept]
        else:
            words = back_off_rare(levels, minimum_events)
        table = pd.DataFrame({
            "season": role_events.season, "game_id": role_events.gameId, "player_id": role_events.player_id,
            "word": words.astype("category"),
            "general_word": levels[2].astype(object).astype("category"),
            "role": role})
        if definitions.include_results and role in ROLES_WITH_RESULTS:
            table = split_by_result(table, role_events, definitions.results_encoding, definitions.shuffle_results_seed)
        tables.append(table)
    return tables, pd.concat(records, ignore_index=True)

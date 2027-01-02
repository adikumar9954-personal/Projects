"""Builds reports/full_findings_report.html: everything this project found, on one page.

Usage: python output/full_findings_report.py     (a second; it only reads result files other scripts have saved)

Numbers in the text come from those files: [[name]] is replaced by the entry of that name in `numbers`.
"""
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ARCHETYPES = Path(__file__).resolve().parents[2] / "nba_player_archetypes"
RECENT, OLDER = "2020-21 to 2025-26", "2014-15 to 2019-20"
SEASON = "2025-26"
ENOUGH_POSSESSIONS = 807       # below this a season's mix is not reliable; see nba_player_archetypes/README.md
MARGIN = 1.96

TEMPLATE = Path(__file__).parent / "full_findings_template.html"


def read(name, folder=REPORTS):
    return json.loads((folder / name).read_text())


def plus(value, digits=1):
    text = f"{abs(value):.{digits}f}"
    return text if float(text) == 0 else ("+" if value > 0 else "\u2212") + text


def with_margin(value, standard_error):
    return f"{plus(value)} \u00b1 {MARGIN * standard_error:.1f}"


def percent(share):
    return f"{100 * share:.0f}%"


def hand_written_descriptions():
    spec = importlib.util.spec_from_file_location("profiles", ARCHETYPES / "output" / "archetype_profiles_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DESCRIPTIONS


def table(headings, rows, numeric_from=1):
    def cells(row, tag):
        return "".join(f'<{tag}{" class=number" if i >= numeric_from else ""}>{cell}</{tag}>' for i, cell in enumerate(row))
    return (f'<div class="scroll"><table><thead><tr>{cells(headings, "th")}</tr></thead><tbody>'
            + "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows) + "</tbody></table></div>")


def main():
    profiles = read("archetype_profiles.json", ARCHETYPES / "reports")
    guarding = read("guarding_overlap_check.json", ARCHETYPES / "reports")
    shooting = read("results_ratings_checks.json", ARCHETYPES / "reports")["checks"]
    test, revised, checks = read("role_overlap_clean_test.json"), read("role_overlap_revised.json"), read("role_overlap_checks.json")
    reasons, beside = read("role_overlap_reasons.json"), read("ratings_beside_roles_revised.json")
    collapsed = read("role_overlap_guarding_collapsed.json")
    windows, duo_checks = read("rating_window_check.json"), read("duo_ratings_checks.json")
    players, duos = pd.read_csv(REPORTS / "player_ratings.csv"), pd.read_csv(REPORTS / "duo_ratings.csv")
    roles = pd.read_csv(ARCHETYPES / "reports" / "broad_role_descriptions.csv")
    names = [a["name"] for a in profiles["archetypes"]]
    words = hand_written_descriptions()

    archetype_rows = []
    for a in profiles["archetypes"]:
        examples = ", ".join(e["player"] for e in a["examples"][:3])
        archetype_rows.append((f'<b>{a["name"]}</b><br>{words[a["name"]]}<br><span class="quiet">{examples}</span>', percent(a["average_share"]),
                               profiles["different_players_mostly_this"][a["name"]],
                               percent(profiles["match_when_redrawn"][a["name"]]["share_at_least_0.9"])))

    creator = {name: revised[name]["versions"] for name in (RECENT, OLDER)} | {"both": revised["both_periods"]}
    labels = {"starting from playing time": "From their playing time (used from here on)",
              "starting from playing time in other seasons": "From their playing time in other seasons",
              "starting from league average, as tested": "From league average, as in the test",
              "players hardly pulled toward any start": "Hardly pulled toward anything"}
    version_rows = [(label, *(with_margin(creator[p][key]["effects"][0], creator[p][key]["standard_errors"][0]) for p in (RECENT, OLDER, "both")))
                    for key, label in labels.items()]

    def shot_row(what, label):
        found = [next(s for s in reasons[p]["shots"] if s["what"] == what) for p in (RECENT, OLDER)]
        return (label, *(with_margin(s["change"], s["standard_error"]) for s in found))
    reason_rows = [shot_row("points above expected, all shots", "Points from making or missing shots"),
                   shot_row("points above expected, shots by the creators", "\u2003on the creators\u2019 own shots"),
                   shot_row("points above expected, shots by their teammates", "\u2003on their teammates\u2019 shots"),
                   shot_row("shots taken by the creators", "Shots the creators take"),
                   shot_row("shots taken by their teammates", "Shots their teammates take")]

    rating_rows = [(name, f'{c["half_believed_at_attempts"]:,.0f}',
                    percent(c["next_season"]["rating"]["explained"]))
                   for name, c in shooting.items() if c["used"]]

    questions = ["A better three-point shooter beside a pure shot creator", "A better finisher at the rim beside a pure shot creator",
                 "Two good three-point shooters", "Better three-point shooting in one of two pure shot creators"]
    beside_rows = [(q, *(with_margin(beside[p][i]["effect"], beside[p][i]["standard_error"]) for p in (RECENT, OLDER, "both_periods")))
                   for i, q in enumerate(questions)]

    signal_rows = [({.25: "A quarter of a season", .5: "Half a season", 1: "One season"}.get(s["seasons"], f'{s["seasons"]:.0f} seasons'),
                    f'{s["typical_possessions"]:,.0f}', percent(s["share"])) for s in windows["share_that_is_signal"]]

    main_duos = duos[duos.minutes_together >= duo_checks["fewest_minutes_of_main_duos"]]
    ends = main_duos.sort_values("difference")
    most_overlap = [(f"{d.player_a} and {d.player_b}", percent(d.shot_creator_a), percent(d.shot_creator_b), plus(d.sum_of_two),
                     plus(d.difference), plus(d.combined_rating)) for d in ends.head(5).itertuples()]
    later = duo_checks["next_quarter"]["as used"]
    made_of = list(profiles["typical_distance_made_of"].items())
    window = {w["window"]: w["improvement"] for w in windows["windows"]}
    effect, error = duo_checks["creator_overlap"]
    seasons_found = {s: v["effects"][0] for p in (OLDER, RECENT) for s, v in revised[p]["by_season"].items()}
    assert len(seasons_found) == 12 and max(seasons_found.values()) < 0
    whole = test["whole_pattern"]
    guard_share = profiles["typical_distance_made_of"]["Whom they guard"]
    talent, situation = (revised[RECENT][k]["effects"][0] for k in ("next_to_talent", "next_to_game_situation"))
    learned = {r["role"]: (r["predicted"], r["found"]) for r in test["roles"]}
    typical = duo_checks["difference"]

    assert all(v["effects"][0] < 0 for p in (OLDER, RECENT) for v in collapsed[p]["by_season"].values())

    def typical_cost(period, version):
        """Points for two players who are each one typical step more of a shot creator than usual."""
        effect = (collapsed[period] if version == "collapsed" else revised)["shot_creators_only"]
        return abs(effect[0] if version == "collapsed" else effect[period][0]) * collapsed[period]["typical_difference_in_shot_creation"][version] ** 2

    clear = main_duos[main_duos.difference.abs() > MARGIN * main_duos.difference_error]
    assert len(clear) == typical["clearly_not_zero"] and clear[["shot_creator_a", "shot_creator_b"]].min().min() > .5

    numbers = {
        "creator_effect": f"{abs(effect):.1f}", "creator_margin": f"{MARGIN * error:.1f}", "creator_signed": plus(effect),
        "version_low": f'{min(abs(v["effects"][0]) for v in creator["both"].values()):.1f}',
        "version_high": f'{max(abs(v["effects"][0]) for v in creator["both"].values()):.1f}',
        "most_lost": f'{abs(typical["lowest_predicted"]):.1f}',
        "player_seasons": f'{profiles["player_seasons"]:,}', "measures": profiles["measures"],
        "mostly_one": percent(profiles["mostly_one"]), "how_many": f'{profiles["archetypes_with_a_tenth_or_more"]:.0f}',
        "described": percent(profiles["described_by_the_nine"]), "changes": percent(1 - profiles["blend_kept_next_season"]),
        "odd_even": f'{profiles["same_player_odd_and_even_games"]:.2f}', "guard_share": percent(guard_share),
        "archetype_table": table(("Archetype", "Share of an average player", "Players mostly this", "Came back in reruns"), archetype_rows),
        "role_table": table(("Role", "Share of an average player", "Players closest to it"),
                            [(r["role"], percent(r["average_share_of_a_player"]), ", ".join(r["closest_players"].split("; ")[:3]))
                             for r in roles.to_dict("records")]),
        "creator_learned": plus(learned["Shot creator"][0]), "creator_tested": plus(learned["Shot creator"][1]),
        "spot_learned": plus(learned["Spot-up shooter"][0]), "spot_tested": plus(learned["Spot-up shooter"][1]),
        "whole_share": percent(whole["share_seen"]), "whole_low": percent(whole["range"][0]), "whole_high": percent(whole["range"][1]),
        "version_table": table(("Where a player\u2019s rating starts", "2020\u201326", "2014\u201320", "Both"), version_rows),
        "reason_table": table(("Two pure shot creators, against the sum of the two", "2020\u201326", "2014\u201320"), reason_rows),
        "talent": plus(talent), "situation": plus(situation), "recent_effect": plus(creator[RECENT]["starting from playing time"]["effects"][0]),
        **{f"{name}_{period}": f"{MARGIN * value:.1f}" for period, key in (("recent", RECENT), ("older", OLDER)) for name, value in (
            ("games_margin", revised[key]["margins_from_left_out_games"][0]), ("margin", creator[key]["starting from playing time"]["standard_errors"][0]))},
        "collapsed_effect": with_margin(*collapsed["shot_creators_only_both_periods"]), "published_effect": with_margin(effect, error),
        "collapsed_spot": with_margin(*(collapsed["both_periods"]["starting from playing time"][k][1] for k in ("effects", "standard_errors"))),
        **{f"{version}_cost_{name}": f"{typical_cost(period, version):.2f}" for version in ("published", "collapsed")
           for name, period in (("recent", RECENT), ("older", OLDER))},
        "older_recovery": percent(checks["estimated_roles"]["recovery"]["Shot creator"]),
        "older_defender": percent(checks["estimated_roles"]["recovery"]["Perimeter defender"]),
        "rating_table": table(("Rating", "Attempts until it is half signal", "Next season\u2019s differences explained"), rating_rows),
        "beside_table": table(("For one typical step in the rating", "2020\u201326", "2014\u201320", "Both"), beside_rows),
        "signal_table": table(("Rated from", "Typical possessions", "Share that is signal"), signal_rows),
        "season_gain": f'{window["last 1 seasons"]:.0f}', "fading_gain": f'{window["counts half after 1.5 seasons"]:.0f}',
        "main_duos": len(main_duos), 
        "duo_margin": f'{duo_checks["combined_rating"]["typical_95_percent_margin"]:.0f}',
        "clearly_better": percent(duo_checks["combined_rating"]["clearly_better_than_two_average_players"]),
        "clearly_not_zero": len(clear), "typical_beyond": f'{typical["typical_size_beyond_predicted"]:.1f}',
        "difference_margin": f'{typical["typical_95_percent_margin"]:.1f}',
        "shows_up": percent(later["share_of_a_gap_that_shows_up"]), "shows_up_margin": f'{100 * MARGIN * later["standard_error"]:.0f}',
        "inside": percent(later["share_inside_95_percent_margin"]),
        "hardly_pulled": percent(duo_checks["next_quarter"]["duos hardly pulled"]["share_of_a_gap_that_shows_up"]),
        "overlap_table": table(("Duo", "Shot creator, first", "Shot creator, second", "Sum of their own ratings", "Difference", "Combined rating"), most_overlap),
        "average_creation": percent(duo_checks["average_shot_creator_share"]),
        "collapsed_guard": percent(guarding["variants"][0]["guarding_share_of_distance"]),
    }

    mixes = pd.read_csv(ARCHETYPES / "reports" / "player_archetype_blends.csv")
    mixes = mixes[(mixes.season == SEASON) & (mixes.offensive_plus_defensive_possessions >= ENOUGH_POSSESSIONS)]
    listed = players.merge(mixes[["player_id", "offensive_plus_defensive_possessions", *names]], on="player_id")
    numbers["players_listed"] = len(listed)
    data = {
        "archetypes": names,
        "test": [[r["role"], r["predicted"], MARGIN * learned_error, r["found"], MARGIN * r["standard_error"]]
                 for r, learned_error in zip(test["roles"], revised[RECENT]["versions"]["starting from league average, as tested"]["standard_errors"])],
        "seasons": [[f"{int(s)}\u2013{(int(s) + 1) % 100:02d}", v["effects"][0], MARGIN * v["standard_errors"][0]]
                    for p in (OLDER, RECENT) for s, v in revised[p]["by_season"].items()],
        "distance": made_of,
        "windows": [[label, window[key]] for label, key in (
            ("This season so far", "this season so far"), ("Last season\u2019s worth of games", "last 1 seasons"), ("Last 2 seasons", "last 2 seasons"),
            ("Last 3 seasons", "last 3 seasons"), ("Last 5 seasons", "last 5 seasons"),
            ("All games, counting half after 1.5 seasons", "counts half after 1.5 seasons"))],
        "players": [[p["name"], p["team"], round(p["rating"], 3), round(MARGIN * p["rating_error"], 1), round(p["offense"], 3), round(p["defense"], 3),
                     [round(p[n], 3) for n in names]] for p in listed.to_dict("records")],
        "duos": [[d.player_a, d.player_b, d.team, round(d.minutes_together), round(d.sum_of_two, 3), round(d.combined_rating, 3),
                  round(MARGIN * d.combined_rating_error, 1), round(d.difference, 3), round(d.predicted_difference, 3)] for d in main_duos.itertuples()],
    }
    page = TEMPLATE.read_text()
    used = set(re.findall(r"\[\[(\w+)\]\]", page))
    if used != set(numbers):
        raise SystemExit(f"Not in numbers: {sorted(used - set(numbers))}. Never used: {sorted(set(numbers) - used)}")
    page = re.sub(r"\[\[(\w+)\]\]", lambda found: str(numbers[found[1]]), page)
    page = page.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    target = REPORTS / "full_findings_report.html"
    target.write_text(page)
    print(f"{target.name}: {len(page) / 1000:.0f} KB, {len(listed)} players, {len(main_duos)} duos")


if __name__ == "__main__":
    main()

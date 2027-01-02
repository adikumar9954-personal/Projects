"""Minutes from substitutions, on a short made-up game."""
import pandas as pd

from data.minutes_together import stints


def event(clock, period, action, team, player, direction=None):
    return {"clock": clock, "period": period, "actionType": action, "subType": direction, "teamId": team, "personId": player}


def test_minutes_follow_the_clock_across_periods():
    # Player 5 leaves with 4:30 left in the first period; 6 stays on. Player 5 is back to start the third period for 1.
    game = [event("PT12M00.00S", 1, "rebound", team, team * 10 + n) for team in (0, 1) for n in range(1, 5)]
    game += [event("PT12M00.00S", 1, "rebound", 1, 15), event("PT04M30.00S", 1, "substitution", 0, 5, "out"),
             event("PT04M30.00S", 1, "substitution", 0, 6, "in"), event("PT12M00.00S", 3, "substitution", 0, 1, "out"),
             event("PT12M00.00S", 3, "substitution", 0, 5, "in"), event("PT00M00.00S", 5, "period", None, 0, "end")]
    time = {}
    for minutes, players in stints(pd.DataFrame(game)):
        for player in players:
            time[player] = time.get(player, 0) + minutes
    assert time[5] == 7.5 + 29 and time[6] == 4.5 + 12 + 29 and time[1] == 24 and time[2] == 53 and time[11] == 53


def test_games_without_two_clean_lineups_are_left_out():
    assert list(stints(pd.DataFrame([event("PT12M00.00S", 1, "rebound", 0, 1)]))) == []

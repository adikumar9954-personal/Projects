"""Every choice in the project, in one place.

The first version was written before any player's archetype blend was looked at. What was
changed for the second version, and why, is in README.md under "What changed".
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_DIRECTORY = Path(__file__).resolve().parent
SOURCE_DIRECTORY = PROJECT_DIRECTORY / "data" / "cache"
REPORTS_DIRECTORY = PROJECT_DIRECTORY / "reports"
RESULTS_REPORTS_DIRECTORY = REPORTS_DIRECTORY / "style_and_results"
SEASONS = (2020, 2021, 2022, 2023, 2024, 2025)
RANDOM_SEED = 20261228


@dataclass(frozen=True)
class EventDefinitions:
    """How raw play-by-play rows become event words.

    Each family lists the raw fields that are crossed, from most general to most
    specific. A combination that is too rare falls back one field at a time, from the
    right. Nothing here says which events matter; the learned distance decides that.
    """

    # role -> crossed fields
    field_order: dict = field(default_factory=lambda: {
        "shoots": ("actionType", "subType", "descriptor_first", "descriptor_second", "descriptor_third", "location", "context"),
        "blocks": ("actionType", "subType", "descriptor_first", "descriptor_second", "descriptor_third", "location", "context"),
        "assists": ("actionType", "subType", "descriptor_first", "descriptor_second", "descriptor_third", "location", "context"),
        # The next three reveal results and are filled only with `include_results`.
        "is_blocked": ("actionType", "subType", "descriptor_first", "descriptor_second", "descriptor_third", "location", "context"),
        "rebounds_own_miss": ("subType", "missed_actionType", "missed_subType", "location", "context"),
        "shoots_free_throw": ("actionType", "subType", "descriptor"),
        "rebounds": ("subType", "missed_actionType", "missed_subType", "location", "context"),
        "turns_over": ("actionType", "subType", "descriptor"),
        "steals": ("actionType", "subType", "descriptor"),
        "commits_foul": ("actionType", "subType", "descriptor", "context"),
        "draws_foul": ("actionType", "subType", "descriptor", "context"),
        "violates": ("actionType", "subType"),
    })
    # Jump balls are left out: opening tip-offs record who starts, not how anyone plays.
    # Context tags that are used. Every other tag found in the data is listed in
    # EXCLUDED_CONTEXT with the reason; an unknown tag raises an error.
    context_tags: tuple = ("fastbreak", "2ndchance", "fromturnover", "inpenalty")
    location_cell_feet: float = 8.0
    minimum_events_per_season: int = 400       # average per season, else back off
    maximum_make_rate_gap: float = 0.10        # result-leakage limit, see README
    include_results: bool = False              # the style-and-results version, see data/results.py
    results_encoding: str = "made and missed"
    shuffle_results_seed: int | None = None    # a check: deal makes out at random, keep style


# Tags that reveal a result. Used as context only with `include_results`.
RESULT_CONTEXT_TAGS = ("defensivegoaltending", "1freethrow", "2freethrow", "3freethrow")


EXCLUDED_CONTEXT = {
    "defensivegoaltending": "exists only on made shots",
    "pointsinthepaint": "a restatement of shot location",
    "1freethrow": "reveals that the fouled shot went in",
    "2freethrow": "reveals that the fouled shot missed",
    "3freethrow": "reveals that the fouled shot missed",
    "team": "team event, not an individual's",
    "deadball": "team event, not an individual's",
    "startperiod": "substitution bookkeeping",
    "mandatory": "timeout bookkeeping",
}


@dataclass(frozen=True)
class Settings:
    events: EventDefinitions = EventDefinitions()

    # Pseudo-observations that pull small samples to the league rate. Kept light, so that
    # how far a player sits from average does not depend on how much he played: cutting
    # heavy-minute players to 1,200 possessions leaves their average distance from the
    # middle at 0.99 of its full size (0.86 with four times this pull, 1.07 with none).
    prior_possessions: float = 50.0            # offensive plus defensive
    prior_teammate_made_shots: float = 5.0
    prior_own_made_shots: float = 5.0
    prior_matchup_possessions: float = 50.0

    # Learning the distance.
    minimum_possessions_per_half: int = 1000   # offensive plus defensive, for learning
    player_split_shares: tuple = (0.5, 0.25, 0.25)  # learn, choose, confirm
    noise_shrinkages: tuple = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)

    # Rule for "enough possessions": smallest season total at which the full-season
    # profile reliability (split-half, Spearman-Brown) is at least this.
    required_reliability: float = 0.80

    # Rule for the number of archetypes. A number is eligible when, across resamples
    # of players (each relearning the distance from half of them), matched blends correlate with the full fit at least this much on
    # average, and the least stable archetype at least this much. Among eligible
    # numbers take the smallest whose held-out distance fit is within one standard
    # error of the best eligible one. It is a clear winner only if the same rule,
    # applied to bootstrap samples of the resamples, picks it at least 80% of the time.
    candidate_archetype_counts: tuple = tuple(range(2, 15))
    minimum_average_stability: float = 0.90
    minimum_worst_archetype_stability: float = 0.75
    clear_winner_share: float = 0.80
    player_resamples: int = 24
    resample_player_share: float = 0.70

    # Rule for the number of broad roles (export_broad_roles.py): the most archetypes that all come
    # back at least this alike (correlation) across the same resamples. It never sees results.
    minimum_broad_role_stability: float = 0.95

    random_starts: int = 40
    random_starts_per_count: int = 10
    random_starts_in_resamples: int = 5
    game_bootstraps: int = 40
    parallel_workers: int = 4
    random_seed: int = RANDOM_SEED

    def with_events(self, **changes):
        return replace(self, events=replace(self.events, **changes))

    def with_results(self):
        """Style and results together: nothing is merged or left out for revealing a make."""
        return self.with_events(include_results=True, maximum_make_rate_gap=float("inf"),
                                context_tags=self.events.context_tags + RESULT_CONTEXT_TAGS)

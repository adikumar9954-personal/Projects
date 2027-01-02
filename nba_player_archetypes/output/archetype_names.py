"""Names were written after the archetypes were fixed, from their evidence lists.

They are labels only. Each is tied to one of the archetype's closest player-seasons; if a
rerun with other settings produces a different archetype there, the name is not used.
"""
NAMES_BY_ANCHOR_PLAYER_SEASON = {
    ("Doug McDermott", 2023): "Spot-up three-point shooter",
    ("Isaac Okoro", 2022): "Corner shooter who defends scorers",
    ("Eric Bledsoe", 2020): "Guard who defends playmakers",
    ("Daniel Gafford", 2022): "Lob-dunking big man",
    ("Donovan Mitchell", 2022): "Pull-up shooting lead guard",
    ("Brandon Ingram", 2023): "Mid-range shot creator",
    ("Brook Lopez", 2023): "Three-point shooting big man",
    ("Zion Williamson", 2023): "Driving forward who draws fouls",
    ("Nikola Jokić", 2020): "Hook- and jump-shooting big man",
}

# The version that also sees makes and misses. It found the same nine (blend correlations with the
# style-only ones are in its validation_checks.json), so they keep their names. One anchor differs.
NAMES_WITH_RESULTS_BY_ANCHOR_PLAYER_SEASON = {
    **{anchor: name for anchor, name in NAMES_BY_ANCHOR_PLAYER_SEASON.items() if anchor[0] != "Nikola Jokić"},
    ("Alperen Sengun", 2023): "Hook- and jump-shooting big man",
}

# The four broad roles of export_broad_roles.py, in the order they are written.
BROAD_ROLES_BY_ANCHOR_PLAYER_SEASON = {
    ("Donovan Mitchell", 2023): "Shot creator",
    ("Sam Hauser", 2023): "Spot-up shooter",
    ("Isaac Okoro", 2023): "Perimeter defender",
    ("Daniel Gafford", 2022): "Big man",
}

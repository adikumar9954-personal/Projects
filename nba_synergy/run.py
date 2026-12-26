"""Two-player synergy pipeline. Usage: python run.py   (about 3 minutes)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from data.possessions import load_all
from models.archetypes import build_features, fit_archetypes, name_archetypes
from models.duos import fit_residual, pair_table, split_half
from models.skills import (family_design, other_season_skills, permute_skills,
                           score_skills, skill_pair_design)
from models.synergy import (SIGMA2, TAU, PlayerModel, aggregate, heldout_test,
                            pair_design, schur, solve_pairs, tune_tau_pair, unshrunk)
from output.html_report import write_report

SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
TAU_PAIR = .4                        # SD of a skill-pair effect (peak of tune_tau_pair)
N_PERM = 40
OUT = ROOT / "reports"


def best(S, b, nm, keep):
    q = tune_tau_pair(S[np.ix_(keep, keep)], b[keep], nm, SIGMA2)
    return q.loc[q.loglik.idxmax()]


def main():
    print("--1. Possessions --")
    poss, counts = load_all(SEASONS)
    poss["half"] = poss.gameId % 2
    table = build_features(poss, counts)
    table, centroids = fit_archetypes(table, 9)
    names = name_archetypes(centroids)
    table["archetype"] = table.arch.map(names).fillna("Fringe")
    skills = score_skills(table)

    print("--2. Player model --")
    m = PlayerModel(aggregate(poss, ("half", "off")), table)
    L, c = m.factor(TAU, SIGMA2)
    C, P, labels = skill_pair_design(m, skills.values)
    Z, nm = np.column_stack([C, P]), C.shape[1]
    noff = sum(l[0] == "off" for l in labels)
    off, dfn = np.arange(nm + noff), np.r_[np.arange(nm), np.arange(nm + noff, Z.shape[1])]
    S, b = schur(m, L, c, Z)

    print("--3. Skill synergies --")
    beta, cov, _ = solve_pairs(S, b, nm, TAU_PAIR, SIGMA2)
    grid = pd.DataFrame(labels, columns=["side", "skill_a", "skill_b"])
    sign = np.where(grid.side == "off", 1, -1)          # positive = good for the duo's team
    grid["effect"], grid["sd"] = sign * beta, np.sqrt(np.diag(cov))
    Cf, Pf, fl = family_design(m, skills)
    Zf, nf = np.column_stack([Cf, Pf]), Cf.shape[1]
    fam = pd.DataFrame(fl, columns=["side", "family_a", "family_b"])
    fam["effect"], fam["se"] = unshrunk(*schur(m, L, c, Zf), nf)
    print(fam.round(2).to_string(index=False))

    print("--4. Is it real? --")
    v = {}
    v["ll_off"], v["ll_def"] = best(S, b, nm, off).loglik, best(S, b, nm, dfn).loglik
    M1, P1, _ = pair_design(m, table.arch.values, 9)
    from scipy.sparse import hstack
    S1, b1 = schur(m, L, c, hstack([M1, P1]).tocsr())
    n1 = M1.shape[1]
    v["ll_onelabel"] = best(S1, b1, n1, np.arange(n1 + P1.shape[1] // 2)).loglik
    gain = lambda S, b: solve_pairs(S, b, nm, TAU_PAIR, SIGMA2)[2]
    v["gain"] = gain(S[np.ix_(off, off)], b[off])
    rng, perm = np.random.default_rng(0), []
    for _ in range(N_PERM):
        c2, p2, _l = skill_pair_design(m, permute_skills(table, skills.values, rng))
        perm.append(gain(*schur(m, L, c, np.column_stack([c2, p2[:, :noff]]))))
    v["perm_mean"], v["perm_max"], v["n_perm"] = np.mean(perm), np.max(perm), N_PERM
    other = other_season_skills(table, skills)
    known = other.notna().all(axis=1).values
    mask = known[m.row[0]].all(1)
    Lo, co = m.factor(TAU, SIGMA2, mask)
    c3, p3, _l = family_design(m, other.fillna(0))
    e, se = unshrunk(*schur(m, Lo, co, np.column_stack([c3, p3]), mask), nf)
    v["other_effect"], v["other_se"], v["other_share"] = e[0], se[0], m.w[mask].sum() / m.w.sum()
    del Lo
    held, (v["held_slope"], v["held_se"]) = heldout_test(m, Z, nm, TAU, TAU_PAIR, SIGMA2, SEASONS)
    by_season = []
    for s in SEASONS:
        mk = m.cells.season.values == s
        e, se = unshrunk(*schur(m, *m.factor(TAU, SIGMA2, mk), Zf, mk), nf)
        by_season.append((f"{s}-{(s + 1) % 100:02d}", e[0], se[0]))
    by_season = pd.DataFrame(by_season, columns=["season", "effect", "se"])

    print("--5. Duos --")
    lam = np.r_[np.full(nm, 1e-2), np.full(len(b) - nm, SIGMA2 / TAU_PAIR ** 2)]
    bz = np.linalg.solve(S + np.diag(lam), b)
    halves = []
    for h in (0, 1):
        mk = m.cells.half.values == h
        halves.append(pair_table(m, fit_residual(m, Z, bz, mk)[0], mk, 0))
    v["duo_r"], tau_duo, v["duo_n"] = split_half(*halves, 800)
    v["duo_sd"] = tau_duo
    everything = np.ones(len(m.w), bool)
    duo = pair_table(m, fit_residual(m, Z, bz, everything)[0], everything, 0).reset_index()
    # Team comes from the possessions themselves, so mid-season trades are right.
    code = pd.Series(table.team.values[m.row[0][:, 0]]).groupby(m.cells.off.values).agg(lambda x: x.mode().iloc[0])
    share = pd.DataFrame({t: pair_table(m, (m.cells.off.values == t).astype(float), everything, 0).v
                          for t in code.index})
    team_id = share.idxmax(axis=1).values        # main team, if traded together
    sk = skills.values
    pred = np.zeros(len(duo))
    for (side, a, d), e in zip(labels, beta):
        if side == "off":
            i, j = skills.columns.get_loc(a), skills.columns.get_loc(d)
            x = sk[duo.i, i] * sk[duo.j, j]
            pred += e * (x if i == j else x + sk[duo.j, i] * sk[duo.i, j])
    season = table.season.values[duo.i]
    base = pd.Series(pred * duo.n).groupby(season).sum() / duo.n.groupby(season).sum()
    keep = duo.n * tau_duo ** 2 / (duo.n * tau_duo ** 2 + SIGMA2)
    duos = pd.DataFrame({
        "season": [f"{s}-{(s + 1) % 100:02d}" for s in season],
        "team": code.reindex(team_id).values,
        "player_a": table.name.values[duo.i], "player_b": table.name.values[duo.j],
        "player_a_id": table.player_id.values[duo.i], "player_b_id": table.player_id.values[duo.j],
        "shared_off_poss": duo.n.astype(int),
        "skill_fit": pred - base.reindex(season).values,       # vs the average duo that season
        "own_residual": duo.v * keep,
    })
    duos["total_fit"] = duos.skill_fit + duos.own_residual
    duos = duos[duos.shared_off_poss >= 500].sort_values("total_fit", ascending=False)

    OUT.mkdir(exist_ok=True)
    players = pd.concat([table[["season", "player_id", "name", "team", "poss", "archetype"]], skills], axis=1)
    players[players.poss >= 300].round(3).to_csv(OUT / "player_skills.csv", index=False)
    grid.round(3).to_csv(OUT / "skill_synergies.csv", index=False)
    duos.round(3).to_csv(OUT / "duo_synergies.csv", index=False)
    v = {k: float(x) for k, x in v.items()}
    v["possessions"], v["games"] = len(poss), int(poss.gameId.nunique())
    (OUT / "validation.json").write_text(json.dumps({**v, "held_out": held.round(3).to_dict("records")}, indent=1))
    write_report(OUT / "synergy_report.html", grid, fam, by_season, duos, players, v)
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()

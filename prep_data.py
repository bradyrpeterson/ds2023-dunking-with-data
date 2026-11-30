"""
prep_data.py: turn the raw Kaggle box scores into the small season-level
tables the dashboard reads.

Run once, locally, after downloading the Kaggle dataset into data/raw/:

    python prep_data.py

Raw data (about 1.8 GB, kept out of git):
    "NBA Dataset: Box Scores and Stats (1947-Today)" by Eoin Moore, Kaggle.

Outputs (a few MB, committed so Binder can read them):
    data/processed/player_seasons.csv   one row per player per season
    data/processed/team_seasons.csv     one row per team per season

Decisions made here (also explained on the dashboard):
  * Seasons 1996-97 through 2025-26. Advanced stats start in 1996-97, and
    the 2026-27 season is still in progress, so it is left out.
  * Regular-season games only (game ids that start with 2, which includes
    NBA Cup group-stage games, since those count in the standings).
  * Impact = PIE (Player Impact Estimate), the NBA's own box-score
    metric: the share of all positive game events (points, rebounds,
    assists, steals, blocks, made shots) minus negative events (misses,
    turnovers, fouls) that a player produced. A season PIE is the sum of
    the player's events divided by the sum of the game totals in the games
    he played. That is how NBA.com builds the season number.
  * Position = the player's official listed position in Players.csv,
    grouped into four roles: Center (listed C only), Big (listed F-C or
    C-F), Forward (F), Guard (G, G-F or F-G). The game-level
    "startingPosition" field is not usable: it labels Shaquille O'Neal a
    guard in 495 starts, so it looks like lineup order, not role.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

FIRST_SEASON, LAST_SEASON = 1996, 2025  # season start years


def season_from_gid(gid: pd.Series) -> pd.Series:
    """Game ids look like 2YYxxxxx: type digit, then 2-digit season start year."""
    yy = gid.str[1:3].astype(int)
    return np.where(yy >= 46, 1900 + yy, 2000 + yy)


def season_label(y: int) -> str:
    return f"{y}-{str(y + 1)[2:]}"


def pie_events(df: pd.DataFrame, p: str = "") -> pd.Series:
    """PIE numerator. `p` lets the same formula run on team columns."""
    return (
        df[p + "points"] + df[p + "fieldGoalsMade"] + df[p + "freeThrowsMade"]
        - df[p + "fieldGoalsAttempted"] - df[p + "freeThrowsAttempted"]
        + df[p + "reboundsDefensive"] + 0.5 * df[p + "reboundsOffensive"]
        + df[p + "assists"] + df[p + "steals"] + 0.5 * df[p + "blocks"]
        - df[p + "foulsPersonal"] - df[p + "turnovers"]
    )


# ---------------------------------------------------------------- teams
print("Reading team games ...")
team_cols = [
    "gameId", "gameDateTimeEst", "teamId", "teamCity", "teamName", "win",
    "teamScore", "opponentScore",
    "fieldGoalsMade", "fieldGoalsAttempted", "threePointersMade",
    "threePointersAttempted", "freeThrowsMade", "freeThrowsAttempted",
    "reboundsOffensive", "reboundsDefensive", "assists", "steals", "blocks",
    "turnovers", "foulsPersonal", "pace", "possessions",
]
tg = pd.read_csv(RAW / "TeamStatisticsExtended.csv",
                 usecols=list(dict.fromkeys(team_cols)), low_memory=False)
tg["gid"] = tg.gameId.astype(str).str.zfill(8)
tg = tg[tg.gid.str[0] == "2"].copy()
tg["season"] = season_from_gid(tg.gid)
tg = tg[tg.season.between(FIRST_SEASON, LAST_SEASON)]
tg["points"] = tg.teamScore

# Game-level PIE denominator: events by BOTH teams in that game.
tg["events"] = pie_events(tg)
game_events = tg.groupby("gid").events.sum().rename("game_events")

# Current franchise name (handles relocations, e.g. Sonics -> Thunder).
tg["date"] = pd.to_datetime(tg.gameDateTimeEst, format="mixed", utc=True)
latest = tg.sort_values("date").groupby("teamId").tail(1)
franchise = (latest.teamCity + " " + latest.teamName).set_axis(latest.teamId)

ts = tg.groupby(["teamId", "season"]).agg(
    team=("teamName", lambda s: s.mode().iat[0]),
    city=("teamCity", lambda s: s.mode().iat[0]),
    games=("gid", "nunique"),
    wins=("win", "sum"),
    pace=("pace", "mean"),
    pts=("points", "sum"),
    opp_pts=("opponentScore", "sum"),
    poss=("possessions", "sum"),
    fga=("fieldGoalsAttempted", "sum"),
    fgm=("fieldGoalsMade", "sum"),
    fg3a=("threePointersAttempted", "sum"),
    ast=("assists", "sum"),
).reset_index()
ts["franchise"] = ts.teamId.map(franchise)
ts["win_pct"] = ts.wins / ts.games
ts["three_rate"] = ts.fg3a / ts.fga              # share of shots that are 3s
ts["ast_pct"] = ts.ast / ts.fgm                  # share of makes assisted
ts["off_rtg"] = 100 * ts.pts / ts.poss
ts["def_rtg"] = 100 * ts.opp_pts / ts.poss
ts["net_rtg"] = ts.off_rtg - ts.def_rtg

# Champions: winner of each season's last playoff game (the Finals clincher).
games = pd.read_csv(RAW / "Games.csv", usecols=["gameId", "gameDateTimeEst",
                    "gameType", "winner"], low_memory=False)
games["gid"] = games.gameId.astype(str).str.zfill(8)
po = games[games.gameType == "Playoffs"].copy()
po["season"] = season_from_gid(po.gid)
po["date"] = pd.to_datetime(po.gameDateTimeEst, format="mixed", utc=True)
champs = po.sort_values("date").groupby("season").tail(1)
champ_set = set(zip(champs.winner, champs.season))
ts["champion"] = [(t, s) in champ_set for t, s in zip(ts.teamId, ts.season)]
assert ts.groupby("season").champion.sum().eq(1).all(), "one champion per season"

ts["season_label"] = ts.season.map(season_label)
ts = ts[["season", "season_label", "teamId", "city", "team", "franchise",
         "games", "wins", "win_pct", "champion", "pace", "three_rate",
         "ast_pct", "off_rtg", "def_rtg", "net_rtg"]]

# -------------------------------------------------------------- players
print("Reading player games (large file, about a minute) ...")
pcols = [
    "personId", "firstName", "lastName", "gameId", "playerteamId",
    "playerteamName", "numMinutes", "points", "assists", "reboundsTotal",
    "reboundsOffensive", "reboundsDefensive", "fieldGoalsMade",
    "fieldGoalsAttempted", "threePointersMade", "threePointersAttempted",
    "freeThrowsMade", "freeThrowsAttempted", "steals", "blocks", "turnovers",
    "foulsPersonal", "usagePercentage", "netRating", "possessions",
]
pg = pd.read_csv(RAW / "PlayerStatisticsExtended.csv", usecols=pcols,
                 low_memory=False)
pg["gid"] = pg.gameId.astype(str).str.zfill(8)


def to_minutes(v: pd.Series) -> pd.Series:
    """Most rows are decimal minutes; about 2,000 are stored as "MM:SS"."""
    out = pd.to_numeric(v, errors="coerce")
    clock = v.astype(str).str.extract(r"^(\d+):(\d{2})$").astype(float)
    return out.fillna(clock[0] + clock[1] / 60)


pg["numMinutes"] = to_minutes(pg.numMinutes)
for c in pcols[7:]:
    pg[c] = pd.to_numeric(pg[c], errors="coerce")

pg = pg[(pg.gid.str[0] == "2") & (pg.numMinutes > 0)].copy()

pg["season"] = season_from_gid(pg.gid)
pg = pg[pg.season.between(FIRST_SEASON, LAST_SEASON)]

# playerteamId is blank for almost all of 2021-22 (in both player files),
# but the team NAME is there, and names are unique within a season.
name_to_id = (tg.drop_duplicates(["season", "teamName"])
              .set_index(["season", "teamName"]).teamId)
by_name = pd.Series(list(zip(pg.season, pg.playerteamName)), index=pg.index).map(name_to_id)
pg["playerteamId"] = pg.playerteamId.fillna(by_name)

pg["events"] = pie_events(pg)
pg = pg.join(game_events, on="gid")

# Note: the dataset's own per-game playerImpactEstimate column does not add
# up to 1 across a game's players (it seems to use on-court totals), so we
# use the published game-total formula above instead.

pg["usage_x_min"] = pg.usagePercentage * pg.numMinutes
pg["net_x_poss"] = pg.netRating * pg.possessions

# Minutes by team within a season -> his main team that season.
team_min = (pg.groupby(["personId", "season", "playerteamId"]).numMinutes
            .sum().reset_index().sort_values("numMinutes")
            .groupby(["personId", "season"]).tail(1)
            .rename(columns={"playerteamId": "teamId"})
            [["personId", "season", "teamId"]])

agg = pg.groupby(["personId", "season"]).agg(
    first=("firstName", "last"),
    last=("lastName", "last"),
    games=("gid", "nunique"),
    minutes=("numMinutes", "sum"),
    pts=("points", "sum"),
    reb=("reboundsTotal", "sum"),
    ast=("assists", "sum"),
    fga=("fieldGoalsAttempted", "sum"),
    fta=("freeThrowsAttempted", "sum"),
    fg3a=("threePointersAttempted", "sum"),
    fg3m=("threePointersMade", "sum"),
    events=("events", "sum"),
    game_events=("game_events", "sum"),
    usage_x_min=("usage_x_min", "sum"),
    net_x_poss=("net_x_poss", "sum"),
    poss=("possessions", "sum"),
).reset_index()

ps = agg.merge(team_min, on=["personId", "season"], how="left")
ps["player"] = (ps["first"].fillna("") + " " + ps["last"].fillna("")).str.strip()
ps["mpg"] = ps.minutes / ps.games
ps["pts_pg"] = ps.pts / ps.games
ps["fg3a_pg"] = ps.fg3a / ps.games
ps["fg3a_per36"] = 36 * ps.fg3a / ps.minutes
ps["three_rate"] = np.where(ps.fga > 0, ps.fg3a / ps.fga, np.nan)
ps["ts_pct"] = ps.pts / (2 * (ps.fga + 0.44 * ps.fta))
ps["pie"] = ps.events / ps.game_events
ps["usage"] = ps.usage_x_min / ps.minutes
ps["on_court_net"] = ps.net_x_poss / ps.poss.replace(0, np.nan)

# Team context for the player's main team.
ps = ps.merge(ts[["teamId", "season", "team", "franchise", "win_pct",
                  "champion"]], on=["teamId", "season"], how="left")

# Bio: listed height/weight, birth date -> age on Feb 1 of the season.
bio = pd.read_csv(RAW / "Players.csv")
bio["birth"] = pd.to_datetime(bio.birthDate, errors="coerce")
bio.loc[bio.birth.dt.year <= 1900, "birth"] = pd.NaT  # placeholder dates
bio["listed_pos"] = np.select(
    [bio.center.eq(1) & bio.forward.ne(1),      # C
     bio.center.eq(1) & bio.forward.eq(1),      # F-C or C-F
     bio.guard.eq(1),                           # G, G-F, F-G
     bio.forward.eq(1)],                        # F
    ["Center", "Big", "Guard", "Forward"], default=None)
bio = bio.set_index("personId")

ps["height_in"] = ps.personId.map(bio.heightInches)
ps["weight_lb"] = ps.personId.map(bio.bodyWeightLbs)
ref = pd.to_datetime(ps.season.astype(str) + "-02-01") + pd.DateOffset(years=1)
ps["age"] = ((ref - ps.personId.map(bio.birth)).dt.days / 365.25).round(1)
ps["position"] = ps.personId.map(bio.listed_pos)

ps["season_label"] = ps.season.map(season_label)
ps = ps[[
    "season", "season_label", "personId", "player", "teamId", "team",
    "franchise", "position", "age", "height_in", "weight_lb", "games",
    "minutes", "mpg", "pts", "fga", "fg3a", "pts_pg", "fg3a_pg", "fg3a_per36", "three_rate",
    "ts_pct", "pie", "usage", "on_court_net", "win_pct", "champion",
]]

num = ps.select_dtypes("float").columns
ps[num] = ps[num].round(4)
ts[ts.select_dtypes("float").columns] = ts.select_dtypes("float").round(4)

ps.to_csv(OUT / "player_seasons.csv", index=False)
ts.to_csv(OUT / "team_seasons.csv", index=False)
print(f"Wrote {len(ps):,} player-seasons and {len(ts):,} team-seasons to {OUT}/")

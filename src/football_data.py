"""College football schedules (CollegeFootballData API) as a real-data test of H1: FBS teams play about the same number
of games (degree nearly flat) and conferences are blocks, a real-world equal-degree block graphon. Loader, graphs,
conference-interval truth and the shuffle, shared by the football scripts. New files only.
  API      https://api.collegefootballdata.com, "Authorization: Bearer $CFBD_API_KEY" (from the environment, never
           written anywhere). Two calls per season, cached as raw JSON under data/football/raw/ (gitignored):
             /teams/fbs?year=Y                                      FBS teams and their conference that season
             /games?year=Y&seasonType=regular&classification=fbs   regular-season games with an FBS team
  graph    one per season: nodes = that season's FBS teams (sorted by school name, so the node order carries nothing about
           conference), edge = the two played at least once in the regular season (completed games, both teams FBS;
           games against non-FBS opponents dropped). Conference title games are regular season in the API and are kept.
  labels   g.graph["conf"] per node: the team's conference that season; independents get the label "FBS Independents" and
           g.graph["indep"] flags them (excluded from ARI)
  truth    conference intervals: conferences in a fixed (alphabetical) order, each a contiguous interval of [0, 1] sized by
           its share of the season's teams, the teams of a conference evenly spaced inside it (school-name order; the order
           within a conference is arbitrary and no score uses it): g.graph["t"]
Run as a script: fetch (or read the cache), the per-season diagnostics and year-to-year membership changes
-> results/football_checks.json and stdout.
  ./run.sh football_data.py          (SEASONS=2014-2019 by default)
"""
import json, os, time, urllib.request
from collections import Counter
from pathlib import Path
import networkx as nx
import numpy as np

SRC = Path(__file__).resolve().parent            # src/: the scripts
ROOT = SRC.parent                                  # the repo: results/, writeup/, data/
RAW = ROOT / "data/football/raw"
BASE = "https://api.collegefootballdata.com"
INDEP = "FBS Independents"


def _range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


SEASONS = _range(os.environ.get("SEASONS", "2014-2019"))


def fetch(path, params, name):
    """Cached GET: data/football/raw/<name>.json if present, else one API call (key from the environment)."""
    f = RAW / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        raise SystemExit("CFBD_API_KEY is not set and %s is not cached" % f)
    url = f"{BASE}{path}?" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                                               "User-Agent": "graphon-em research script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode())
    RAW.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))
    print(f"  fetched {path} {params} -> {f.relative_to(ROOT)} ({len(data)} records)", flush=True)
    time.sleep(0.5)
    return data


def season_raw(year):
    teams = fetch("/teams/fbs", dict(year=year), f"teams_fbs_{year}")
    games = fetch("/games", dict(year=year, seasonType="regular", classification="fbs"), f"games_regular_fbs_{year}")
    return teams, games


def _get(d, *keys):
    for k in keys:                                  # the API is camelCase (v2); older dumps were snake_case
        if k in d:
            return d[k]
    return None


def season_graph(year):
    """The season's graph (nodes 0..n-1 in school-name order) with conf, indep, school, t, division and game counts."""
    teams, games = season_raw(year)
    teams = sorted(teams, key=lambda t: t["school"])
    ids = {t["id"]: i for i, t in enumerate(teams)}
    n = len(teams)
    conf = [t["conference"] or INDEP for t in teams]
    g = nx.Graph(); g.add_nodes_from(range(n))
    played = Counter()
    kept = dropped_non_fbs = not_completed = 0
    for x in games:
        h, a = _get(x, "homeId", "home_id"), _get(x, "awayId", "away_id")
        if _get(x, "seasonType", "season_type") not in (None, "regular"):
            continue
        if h not in ids or a not in ids:
            dropped_non_fbs += 1
            continue
        if _get(x, "completed") is False or _get(x, "homePoints", "home_points") is None:
            not_completed += 1
            continue
        i, j = ids[h], ids[a]
        if i == j:
            continue
        g.add_edge(i, j); played[(min(i, j), max(i, j))] += 1; kept += 1
    order = sorted(set(conf))
    share = Counter(conf)
    t = np.empty(n); left = 0.0
    for c in order:
        members = [i for i in range(n) if conf[i] == c]
        w = share[c] / n
        t[members] = left + w * (np.arange(len(members)) + 0.5) / len(members)
        left += w
    g.graph.update(year=year, conf=conf, indep=np.array([c == INDEP for c in conf]), school=[tm["school"] for tm in teams],
                   division=[tm.get("division") for tm in teams], t=t, conf_order=order, games=kept, repeat_pairs=sum(v > 1 for v in played.values()),
                   dropped_non_fbs=dropped_non_fbs, not_completed=not_completed, played=played)
    return g


def layout(graphs):
    """A fixed conference layout for a set of seasons: {label: (left, right)}, labels in alphabetical order, each width the
    label's mean share of teams over the given seasons (the train seasons; labels only, no edges), so a W fit on some
    seasons has its blocks on the same cells in every season."""
    labels = sorted({c for g in graphs for c in g.graph["conf"]})
    share = np.array([np.mean([g.graph["conf"].count(c) / g.number_of_nodes() for g in graphs]) for c in labels])
    edges = np.concatenate([[0.0], np.cumsum(share / share.sum())])
    return {c: (float(edges[k]), float(edges[k + 1])) for k, c in enumerate(labels)}


def set_truth(g, lay):
    """Truth under a fixed layout: g.graph["t"] (each conference's teams evenly spaced inside its interval, school order)
    and g.graph["block"] (the label's index in the layout). A label missing from the layout raises."""
    conf = g.graph["conf"]; names = list(lay)
    t = np.empty(len(conf)); block = np.empty(len(conf), dtype=np.int64)
    for k, c in enumerate(names):
        members = [i for i in range(len(conf)) if conf[i] == c]
        a, b = lay[c]
        t[members] = a + (b - a) * (np.arange(len(members)) + 0.5) / max(len(members), 1)
        block[members] = k
    missing = set(conf) - set(names)
    if missing:
        raise ValueError(f"labels not in the layout: {missing}")
    g.graph.update(t=t, block=block)
    return g


def cell_blocks(lay, cand):
    """Block index of each grid cell (its centre's interval; the last interval closed at 1)."""
    rights = np.array([b for _, b in lay.values()])
    return np.minimum(np.searchsorted(rights, np.asarray(cand), side="right"), len(rights) - 1)


def shuffle(g, rng):
    """Relabel node v as pi[v] (em_positions.py's relabel, as dd_data.shuffle): nodes inserted and edges listed in the new
    label order; the per-node attributes and the truth carried in the new order, pi in h.graph["perm"]."""
    n = g.number_of_nodes(); pi = rng.permutation(n)
    h = nx.Graph(); h.add_nodes_from(range(n))
    h.add_edges_from(sorted((min(pi[u], pi[v]), max(pi[u], pi[v])) for u, v in g.edges()))
    inv = np.argsort(pi)                                            # new label -> old node
    h.graph.update(year=g.graph["year"], t=np.asarray(g.graph["t"])[inv], conf=[g.graph["conf"][k] for k in inv],
                   indep=np.asarray(g.graph["indep"])[inv], perm=pi, conf_order=g.graph["conf_order"])
    if "block" in g.graph:
        h.graph["block"] = np.asarray(g.graph["block"])[inv]
    if "school" in g.graph:
        h.graph["school"] = [g.graph["school"][k] for k in inv]
    return h


def diagnostics(g):
    n = g.number_of_nodes(); conf = g.graph["conf"]
    d = np.array([g.degree(i) for i in range(n)], dtype=np.float64)
    played = g.graph["played"]
    games_in = sum(v for (i, j), v in played.items() if conf[i] == conf[j] and conf[i] != INDEP)
    games_ind = sum(v for (i, j), v in played.items() if conf[i] == INDEP or conf[j] == INDEP)
    sizes = Counter(conf)
    return dict(year=g.graph["year"], teams=n, edges=g.number_of_edges(), games=g.graph["games"], repeat_pairs=g.graph["repeat_pairs"],
                dropped_non_fbs_games=g.graph["dropped_non_fbs"], not_completed=g.graph["not_completed"],
                mean_degree=float(d.mean()), degree_sd=float(d.std(ddof=1)), degree_cv=float(d.std(ddof=1) / d.mean()),
                degree_min=int(d.min()), degree_max=int(d.max()),
                frac_games_within_conference=games_in / g.graph["games"], frac_games_with_independent=games_ind / g.graph["games"],
                frac_edges_within_conference=float(np.mean([conf[i] == conf[j] and conf[i] != INDEP for i, j in g.edges()])),
                conferences=len([c for c in sizes if c != INDEP]), independents=sizes.get(INDEP, 0),
                conference_sizes=dict(sorted(sizes.items())), components=nx.number_connected_components(g))


def membership_changes(g0, g1):
    a = dict(zip(g0.graph["school"], g0.graph["conf"])); b = dict(zip(g1.graph["school"], g1.graph["conf"]))
    return dict(joined_fbs=sorted(f"{s} ({b[s]})" for s in b.keys() - a.keys()), left_fbs=sorted(f"{s} ({a[s]})" for s in a.keys() - b.keys()),
                switched=sorted(f"{s}: {a[s]} -> {b[s]}" for s in a.keys() & b.keys() if a[s] != b[s]))


if __name__ == "__main__":
    graphs = [season_graph(y) for y in SEASONS]
    rows = [diagnostics(g) for g in graphs]
    changes = {f"{g0.graph['year']}->{g1.graph['year']}": membership_changes(g0, g1) for g0, g1 in zip(graphs, graphs[1:])}
    for r in rows:
        print(f"{r['year']}: {r['teams']} teams, {r['conferences']} conferences + {r['independents']} independents; {r['games']} FBS-FBS games "
              f"({r['repeat_pairs']} repeat pairs, {r['dropped_non_fbs_games']} vs non-FBS dropped, {r['not_completed']} not completed), "
              f"{r['edges']} edges; degree mean {r['mean_degree']:.2f} sd {r['degree_sd']:.2f} CV {r['degree_cv']:.3f} "
              f"[{r['degree_min']}, {r['degree_max']}]; games within a conference {r['frac_games_within_conference']:.3f}, "
              f"with an independent {r['frac_games_with_independent']:.3f}; components {r['components']}")
        print("    sizes: " + ", ".join(f"{c} {k}" for c, k in r["conference_sizes"].items()))
    for k, c in changes.items():
        print(f"{k}: joined FBS {c['joined_fbs'] or '-'}; left FBS {c['left_fbs'] or '-'}; switched {c['switched'] or '-'}")
    json.dump(dict(seasons=rows, changes=changes), open(ROOT / "results/football_checks.json", "w"), indent=1)

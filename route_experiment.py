"""
Name: Liya Tekie, Daisy BM, Andyn Lam
Course: CPSC 323 Final Project

ML-Assisted Route Planning in Spokane: the full experiment.

What this script does (one run, about 1-3 minutes):
  1. Loads our saved Spokane road graph (data/spokane_drive.graphml).
  2. Simulates "true" travel times that change with rush hour, road type,
     traffic signals and road-specific randomness (the model can't see that part).
  3. Trains Linear Regression, k-NN and Random Forest to predict those times,
     compares them against simple baselines with 5-fold cross-validation,
     and tests on road segments the models never saw.
  4. Uses the best model's predictions as edge costs for OUR OWN A* search,
     and compares the routes it finds against routing by shortest distance,
     by speed limit, and by historical road-type averages, plus an oracle.
  5. Compares A* against UCS (nodes expanded, runtime).
  6. Adds noise to the predictions to see how route quality drops.

Results go to results/ (CSV tables + PNG figures).
Only needs: networkx, numpy, pandas, scikit-learn, matplotlib.
"""

import heapq
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RNG = np.random.default_rng(42)
GRAPH_FILE = "data/spokane_drive.graphml"
OUT = "results"
os.makedirs(OUT, exist_ok=True)

N_PAIRS = 100                 # origin-destination pairs per departure hour
TEST_HOURS = [8, 13, 17]      # morning rush, midday, evening rush

# ---------------------------------------------------------------------------
# 1. Load the road graph
# ---------------------------------------------------------------------------
print("Loading graph...")
M = nx.read_graphml(GRAPH_FILE, force_multigraph=True)

# Collapse parallel edges (rare) into a simple directed graph: keep the fastest one.
G = nx.DiGraph()
for n, d in M.nodes(data=True):
    G.add_node(n, x=float(d["x"]), y=float(d["y"]),
               signal=d.get("highway") == "traffic_signals",
               stop=d.get("highway") == "stop")
for u, v, d in M.edges(data=True):
    hw = d.get("highway", "unclassified")
    if hw.startswith("["):                       # e.g. "['primary', 'secondary']"
        hw = hw.strip("[]").split(",")[0].strip(" '\"")
    e = dict(length=float(d["length"]), speed_kph=float(d["speed_kph"]),
             free_time=float(d["travel_time"]), highway=hw)
    if not G.has_edge(u, v) or e["free_time"] < G[u][v]["free_time"]:
        G.add_edge(u, v, **e)

# Work on the largest strongly connected part so every trip has a route.
G = G.subgraph(max(nx.strongly_connected_components(G), key=len)).copy()
edges = pd.DataFrame([dict(u=u, v=v, **d) for u, v, d in G.edges(data=True)])
edges["edge_id"] = np.arange(len(edges))
edges["signal_at_end"] = edges["v"].map(lambda n: int(G.nodes[n]["signal"]))
edges["stop_at_end"] = edges["v"].map(lambda n: int(G.nodes[n]["stop"]))
print(f"  {G.number_of_nodes()} intersections, {G.number_of_edges()} road segments")

VMAX_MS = edges["speed_kph"].max() / 3.6        # fastest speed anywhere (m/s)

# ---------------------------------------------------------------------------
# 2. Simulate "true" travel times
# ---------------------------------------------------------------------------
# How much slower each road type gets at the worst of rush hour.
# Motorway value is based on WSDOT's Spokane I-90 data: the 7.5-mile Argonne-to-Division
# trip takes ~10 min in the AM peak and ~12 min in the PM peak vs ~7 min at the speed limit.
PEAK_SLOWDOWN = {"motorway": 1.55, "trunk": 1.50, "primary": 1.45, "secondary": 1.35,
                 "tertiary": 1.20, "residential": 1.08, "unclassified": 1.08,
                 "living_street": 1.05}

def road_class(hw):
    return hw.replace("_link", "")

def rush_hour_level(hour):
    """0 = empty roads, 1 = worst evening rush. Two bumps: ~8am and ~5pm."""
    am = 0.8 * math.exp(-((hour - 8) ** 2) / (2 * 1.0 ** 2))
    pm = 1.0 * math.exp(-((hour - 17) ** 2) / (2 * 1.2 ** 2))
    midday = 0.25 if 10 <= hour <= 15 else 0.0
    return max(am, pm, midday)

# A hidden per-road factor: some roads are just worse than their type suggests
# (bad merges, school zones...). The model never sees this, so it can't be perfect.
edges["hidden_factor"] = np.exp(RNG.normal(0, 0.12, len(edges)))

def true_time(df, hour, noise=True):
    level = rush_hour_level(hour)
    slow = df["highway"].map(lambda h: PEAK_SLOWDOWN.get(road_class(h), 1.1))
    t = df["free_time"] * (1 + (slow - 1) * level) * df["hidden_factor"]
    t = t + df["signal_at_end"] * 10 * (1 + level) + df["stop_at_end"] * 4
    if noise:
        t = t * np.exp(RNG.normal(0, 0.05, len(df)))      # day-to-day variation
    return t

# ---------------------------------------------------------------------------
# 3. Build the training table and compare models
# ---------------------------------------------------------------------------
# Hold out 20% of ROAD SEGMENTS (not rows) so the test checks roads the model never saw.
test_ids = set(RNG.choice(edges["edge_id"], size=len(edges) // 5, replace=False))

rows = []
for h in range(24):
    df = edges.copy()
    df["hour"] = h
    df["true_time"] = true_time(df, h)
    rows.append(df)
table = pd.concat(rows, ignore_index=True)
table["hour_sin"] = np.sin(2 * np.pi * table["hour"] / 24)
table["hour_cos"] = np.cos(2 * np.pi * table["hour"] / 24)

train = table[~table["edge_id"].isin(test_ids)].sample(40000, random_state=1)
test = table[table["edge_id"].isin(test_ids)].sample(15000, random_state=2)

NUM = ["length", "speed_kph", "free_time", "hour_sin", "hour_cos", "signal_at_end", "stop_at_end"]
CAT = ["highway"]
FEATURES = NUM + CAT
TARGET = "true_time"

def preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

models = {
    "Linear Regression": LinearRegression(),
    "k-NN (k=10)": KNeighborsRegressor(n_neighbors=10, weights="distance"),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                           random_state=42, n_jobs=-1),
}

# Baselines that need no ML:
#   speed limit  -> predict the free-flow time (length / speed limit)
#   class mean   -> the average time of that road type (from our proposal)
#   class x hour -> free-flow time x the average slowdown for that road type and hour
class_mean = train.groupby("highway")["true_time"].mean()
ratio = (train["true_time"] / train["free_time"]).groupby([train["highway"], train["hour"]]).mean()

def baseline_predict(name, df):
    if name == "Speed limit (no ML)":
        return df["free_time"].values
    if name == "Road-type average (no ML)":
        return df["highway"].map(class_mean).fillna(train["true_time"].mean()).values
    keys = list(zip(df["highway"], df["hour"]))
    return df["free_time"].values * np.array([ratio.get(k, 1.0) for k in keys])

def scores(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=math.sqrt(mean_squared_error(y, p)),
                R2=r2_score(y, p))

results = []
for name in ["Speed limit (no ML)", "Road-type average (no ML)", "Road-type x hour average (no ML)"]:
    results.append({"Model": name, "CV RMSE": np.nan,
                    **{f"Test {k}": v for k, v in scores(test[TARGET], baseline_predict(name, test)).items()}})

cv = GroupKFold(n_splits=5)
fitted = {}
for name, model in models.items():
    print(f"Training {name}...")
    pipe = Pipeline([("prep", preprocessor()), ("model", model)])
    cvs = cross_validate(pipe, train[FEATURES], train[TARGET], groups=train["edge_id"], cv=cv,
                         scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(-cvs["test_score"]).mean()
    pipe.fit(train[FEATURES], train[TARGET])
    fitted[name] = pipe
    pred = np.maximum(pipe.predict(test[FEATURES]), 0)
    results.append({"Model": name, "CV RMSE": cv_rmse,
                    **{f"Test {k}": v for k, v in scores(test[TARGET], pred).items()}})

model_df = pd.DataFrame(results)
model_df.to_csv(f"{OUT}/model_comparison.csv", index=False)
print("\nPrediction accuracy (test = road segments never seen in training):")
print(model_df.round(3).to_string(index=False))

ml_only = model_df.dropna(subset=["CV RMSE"])
best_name = ml_only.loc[ml_only["CV RMSE"].idxmin(), "Model"]
best = fitted[best_name]
print(f"\nBest model by cross-validation: {best_name}")

# ---------------------------------------------------------------------------
# 4. Our own A* and UCS
# ---------------------------------------------------------------------------
def haversine_m(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (G.nodes[a]["y"], G.nodes[a]["x"],
                                                G.nodes[b]["y"], G.nodes[b]["x"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))

def search(start, goal, cost, use_heuristic=True, heuristic_scale=1 / VMAX_MS):
    """A* (use_heuristic=True) or UCS (False). cost: dict (u, v) -> edge cost.
    Heuristic = straight-line distance / fastest possible speed: never overestimates
    the remaining time, so A* still returns the optimal route."""
    h = (lambda n: haversine_m(n, goal) * heuristic_scale) if use_heuristic else (lambda n: 0.0)
    frontier = [(h(start), 0.0, start)]
    best_g = {start: 0.0}
    parent = {start: None}
    expanded = 0
    closed = set()
    while frontier:
        f, g, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], g, expanded
        for nxt in G.successors(node):
            g2 = g + cost[(node, nxt)]
            if g2 < best_g.get(nxt, float("inf")):
                best_g[nxt] = g2
                parent[nxt] = node
                heapq.heappush(frontier, (g2 + h(nxt), g2, nxt))
    return None, float("inf"), expanded

# ---------------------------------------------------------------------------
# 5. Routing experiment
# ---------------------------------------------------------------------------
nodes = list(G.nodes)
pairs = []
while len(pairs) < N_PAIRS:
    a, b = RNG.choice(nodes, 2, replace=False)
    if haversine_m(a, b) > 2000:              # at least 2 km apart
        pairs.append((a, b))

def edge_frame(hour):
    df = edges.copy()
    df["hour"] = hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df

def as_cost(df, values, min_time=True):
    vals = np.asarray(values, dtype=float)
    if min_time:   # a road can't be driven faster than the top speed -> keeps A* admissible
        vals = np.maximum(vals, df["length"].values / VMAX_MS)
    return dict(zip(zip(df["u"], df["v"]), vals))

route_rows, search_rows = [], []
example = None
for hour in TEST_HOURS:
    df = edge_frame(hour)
    truth = as_cost(df, true_time(df, hour, noise=False))        # what the trip really takes
    methods = {
        "Shortest distance": (as_cost(df, df["length"], min_time=False), 1.0),
        "Speed limit": (as_cost(df, df["free_time"]), 1 / VMAX_MS),
        "Road-type x hour avg": (as_cost(df, baseline_predict("x", df)), 1 / VMAX_MS),
        f"ML ({best_name})": (as_cost(df, best.predict(df[FEATURES])), 1 / VMAX_MS),
        "Oracle (true times)": (truth, 1 / VMAX_MS),
    }
    print(f"\nRouting {N_PAIRS} trips departing at {hour}:00 ...")
    for i, (a, b) in enumerate(pairs):
        for m, (cost, hs) in methods.items():
            path, _, exp = search(a, b, cost, True, hs)
            real = sum(truth[(p, q)] for p, q in zip(path, path[1:]))
            route_rows.append(dict(hour=hour, pair=i, method=m, true_min=real / 60))
            if hour == 17 and i == 0:
                example = example or {}
                example[m] = path
        # A* vs UCS on the ML costs
        ml_cost = methods[f"ML ({best_name})"][0]
        for algo, use_h in [("A*", True), ("UCS", False)]:
            t0 = time.perf_counter()
            _, c, exp = search(a, b, ml_cost, use_h)
            search_rows.append(dict(hour=hour, pair=i, algo=algo, cost=c, expanded=exp,
                                    ms=(time.perf_counter() - t0) * 1000))

routes = pd.DataFrame(route_rows)
oracle = routes[routes.method == "Oracle (true times)"].set_index(["hour", "pair"])["true_min"]
routes["pct_over_oracle"] = routes.apply(lambda r: 100 * (r.true_min / oracle[(r.hour, r.pair)] - 1), axis=1)
routes.to_csv(f"{OUT}/route_results.csv", index=False)

order = ["Shortest distance", "Speed limit", "Road-type x hour avg", f"ML ({best_name})", "Oracle (true times)"]
summary = (routes.groupby("method")[["true_min", "pct_over_oracle"]].mean().reindex(order))
by_hour = routes.pivot_table(index="method", columns="hour", values="pct_over_oracle").reindex(order)
summary.to_csv(f"{OUT}/route_summary.csv")
by_hour.to_csv(f"{OUT}/route_pct_over_oracle_by_hour.csv")
print("\nAverage REAL trip time of the route each method picks:")
print(summary.round(2).to_string())
print("\n% slower than the best possible route, by departure hour:")
print(by_hour.round(2).to_string())

sp = summary.loc["Speed limit", "true_min"]
ml = summary.loc[f"ML ({best_name})", "true_min"]
orc = summary.loc["Oracle (true times)", "true_min"]
gap = 100 * (sp - ml) / (sp - orc) if sp > orc else float("nan")
print(f"\nML closes {gap:.0f}% of the gap between speed-limit routing and the oracle.")

srch = pd.DataFrame(search_rows)
srch.to_csv(f"{OUT}/astar_vs_ucs.csv", index=False)
same = (srch.pivot_table(index=["hour", "pair"], columns="algo", values="cost")
        .pipe(lambda t: np.allclose(t["A*"], t["UCS"])))
s_sum = srch.groupby("algo")[["expanded", "ms"]].mean()
print("\nA* vs UCS (same ML edge costs):")
print(s_sum.round(1).to_string())
print("Same optimal cost on every trip:", same)

# ---------------------------------------------------------------------------
# 6. Sensitivity: what if the model were worse?
# ---------------------------------------------------------------------------
df = edge_frame(17)
truth = as_cost(df, true_time(df, 17, noise=False))
base_pred = best.predict(df[FEATURES])
noise_rows = []
for sigma in [0.0, 0.1, 0.25, 0.5, 1.0]:
    noisy = base_pred * np.exp(RNG.normal(0, sigma, len(base_pred)))
    cost = as_cost(df, noisy)
    pct = []
    for i, (a, b) in enumerate(pairs):
        path, _, _ = search(a, b, cost)
        real = sum(truth[(p, q)] for p, q in zip(path, path[1:]))
        pct.append(100 * (real / 60 / oracle[(17, i)] - 1))
    noise_rows.append(dict(noise_sigma=sigma, pct_over_oracle=np.mean(pct)))
noise_df = pd.DataFrame(noise_rows)
noise_df.to_csv(f"{OUT}/noise_sensitivity.csv", index=False)
print("\nAdding noise to predictions (5pm trips):")
print(noise_df.round(2).to_string(index=False))

# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
plot = model_df.set_index("Model")["Test RMSE"]
ax.barh(plot.index, plot.values, color=["#b8b8b8"] * 3 + ["#4c78a8"] * 3)
ax.set_xlabel("Test RMSE (seconds per road segment, lower is better)")
ax.invert_yaxis()
plt.tight_layout(); plt.savefig(f"{OUT}/fig_model_rmse.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(len(order)), summary["pct_over_oracle"], color=["#b8b8b8"] * 3 + ["#4c78a8", "#59a14f"])
ax.set_xticks(range(len(order)), [o.replace(" (", "\n(") for o in order], fontsize=8)
ax.set_ylabel("% slower than best possible route")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_route_quality.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(noise_df["noise_sigma"], noise_df["pct_over_oracle"], marker="o", color="#4c78a8")
ax.set_xlabel("Noise added to predictions (sigma)")
ax.set_ylabel("% slower than best possible route")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_noise.png", dpi=150); plt.close()

if example:
    fig, ax = plt.subplots(figsize=(7, 7))
    for u, v in G.edges():
        ax.plot([G.nodes[u]["x"], G.nodes[v]["x"]], [G.nodes[u]["y"], G.nodes[v]["y"]],
                color="#dddddd", lw=0.3, zorder=1)
    colors = {"Shortest distance": "#e15759", f"ML ({best_name})": "#4c78a8"}
    for m, c in colors.items():
        p = example[m]
        ax.plot([G.nodes[n]["x"] for n in p], [G.nodes[n]["y"] for n in p], color=c, lw=2.5,
                label=m, zorder=2)
    ax.legend(); ax.set_axis_off(); ax.set_aspect(1 / math.cos(math.radians(47.66)))
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_example_route.png", dpi=150); plt.close()

print(f"\nAll results saved in {OUT}/")

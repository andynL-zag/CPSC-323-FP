# ML-Assisted Route Planning in Spokane

**CPSC 323 Final Project: Search + Machine Learning**


Liya Tekie · Andyn Lam · Daisy Barajas-Manzo

Can machine-learned travel times help A* find routes that are actually faster than routing by distance or speed limit? We trained regression models to predict how long each road segment in Spokane, WA takes to drive at a given hour, then used those predictions as the edge costs for our own A* search.

**Result:** over 300 test trips, routes from ML + A* were only **2.9% slower** than the best possible route. Shortest-distance routes were 14.9% slower and speed-limit routes 16.8% slower. That closes **82% of the gap** between speed-limit routing and the best possible route.

---

## How to run

Requires Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python spokane_map.py              # 1. download Spokane's road network (1-3 min, first run only)
python route_experiment.py         # 2. run the full experiment (about 2 min); results go to results/
```

`data/` already contains the downloaded road network, so you can skip step 1.

`analysis.py` is our first model comparison (see "Project history" below). Run it with `python analysis.py`.

---

## Files

| File | What it does |
|---|---|
| `spokane_map.py` | Downloads every drivable road in Spokane from OpenStreetMap with OSMnx, adds speed limits and free-flow travel times, and saves `data/spokane_drive.graphml` and `data/spokane_edges.csv`. |
| `route_experiment.py` | **The main experiment.** Simulates realistic traffic, trains and compares the ML models, runs our A* and UCS, compares routes against baselines, and runs the noise test. Writes everything to `results/`. |
| `analysis.py` | First version of the model comparison (Linear Regression, k-NN, Random Forest) on the raw road data, plus a demo route from Gonzaga University to WSU Spokane. |
| `training_functions.py` | Helper functions for `analysis.py`: bar plots of model scores and the demo route. |
| `data/` | The Spokane road network: the graph (8,955 intersections, 26,039 road segments) and a table with one row per road segment. See `data/README.md`. |
| `results/` | Tables (`.csv`) and figures (`.png`) produced by `route_experiment.py`. |
| `requirements.txt` | Python libraries to install. |

---

## How it works

```
OpenStreetMap road graph ──► simulated "true" travel times (rush hour, road type, signals)
                                        │
                                        ▼
                   ML model predicts each road's travel time at the departure hour
                                        │
                                        ▼
                   A* finds the route with the lowest total predicted time
                                        │
                                        ▼
                   Route is scored with the TRUE travel times
```

**1. Data.** Spokane's real road network from OpenStreetMap: intersections are nodes, one-way road segments are edges with length, road type and speed limit. The experiment uses the largest connected part (8,893 intersections, 25,892 segments) so every trip has a route.

**2. Simulated traffic.** No public dataset gives Spokane travel times for every road at every hour, so we simulate them:

`true time = free-flow time × rush-hour slowdown × hidden road factor + signal/stop delay`, with ±5% day-to-day noise.

- **Rush-hour slowdown** peaks around 8am and 5pm and depends on road type: up to 1.55× on I-90, 1.45× on primary arterials, 1.08× on residential streets. The highway value is based on WSDOT's Spokane I-90 data: the 7.5-mile Argonne-to-Division trip takes about 10 min in the morning peak vs about 7 min at the speed limit.
- **Signal delay:** 10-20 s at each of the 343 traffic-signal intersections (more at rush hour); 4 s at stop signs.
- **Hidden road factor:** a random ±12% per road that the model never sees, so no model can be perfect.

**3. Machine learning.** Each row is one road segment at one hour. Features: length, speed limit, free-flow time, road type (one-hot), hour of day (as sine/cosine), traffic signal or stop sign at the end. Target: true travel time in seconds.
- Models: Linear Regression, k-NN (k = 10, distance-weighted, scaled features), Random Forest (100 trees).
- 20% of road segments are held out entirely as the test set, so we test on roads the model never saw.
- The model is chosen by 5-fold cross-validation grouped by road (`GroupKFold`), scored with RMSE.
- Baselines with no ML: speed-limit time, road-type average, road-type × hour average.

**4. Search.** We implemented A* and UCS ourselves with a priority queue (`heapq`) to count nodes expanded.
- Edge cost = the model's predicted travel time at the departure hour.
- Heuristic h(n) = straight-line distance to the goal ÷ 96.6 km/h (the fastest speed limit in Spokane). No road can be driven faster, so h never overestimates (admissible) and A* returns the optimal route.
- Predictions are clipped so no road is predicted faster than that speed, which keeps the heuristic admissible.
- UCS is the same code with h(n) = 0.

**5. Evaluation.** 100 random origin-destination pairs (at least 2 km apart), each routed at 8am, 1pm and 5pm (300 trips). Every method runs A* on its own edge costs, and each chosen route is scored with the true travel times.

---

## Results

**Prediction accuracy** (test set = road segments never seen in training; errors in seconds per segment, average segment ≈ 11 s)

| Model | MAE (s) | RMSE (s) | R² |
|---|---|---|---|
| Road-type average (no ML) | 5.77 | 11.59 | 0.00 |
| Road-type × hour average (no ML) | 2.39 | 5.14 | 0.80 |
| Speed limit (no ML) | 1.77 | 3.46 | 0.91 |
| Random Forest | 1.38 | 4.13 | 0.87 |
| k-NN (k = 10) | 1.42 | 2.32 | 0.96 |
| **Linear Regression** (best by cross-validation) | **1.33** | **2.16** | **0.97** |

**Route quality** (300 trips; true travel time of the route each method picks)

| Edge costs used by A* | Avg trip (min) | % slower than best possible |
|---|---|---|
| Shortest distance | 16.6 | +14.9% |
| Speed limit | 16.7 | +16.8% |
| Road-type × hour average | 15.7 | +8.8% |
| **ML predictions (Linear Regression)** | **14.8** | **+2.9%** |
| Oracle (true times, best possible) | 14.3 | 0% |

- ML + A* closes **82%** of the gap between speed-limit routing and the oracle.
- The ML route was faster than the shortest-distance route on **89%** of trips.

**A* vs UCS** (same ML edge costs): A* expanded **29% fewer** intersections (3,538 vs 4,952 on average) and found the same optimal cost on all 300 trips. Median runtime was about the same (~15 ms), because the heuristic is weak (most streets are 40 km/h, not 96.6) and computing it costs time.

**Noise test** (5pm trips): adding random error to the predictions makes routes worse gradually: +4.3% with no noise, +7.4% at σ = 0.25, +22.0% at σ = 1.0 (about as bad as speed-limit routing).

---

## Project history and limitations

- **Simulated traffic.** The "true" travel times are simulated (calibrated to WSDOT data), not measured. Next steps: real WSDOT/SRTC speed data, predicting the slowdown ratio instead of raw seconds (so tree models handle long roads), and a tighter A* heuristic.

## Data sources

- [OpenStreetMap](https://www.openstreetmap.org) via [OSMnx](https://osmnx.readthedocs.io): Spokane road network 
- [WSDOT Multimodal Mobility Dashboard – Spokane](https://wsdot.wa.gov/about/data/multimodal-mobility-dashboard/dashboard/spokane/default.htm): I-90 peak travel times used to calibrate rush-hour slowdown

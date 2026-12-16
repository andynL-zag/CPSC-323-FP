"""
Name: Liya Tekie, Daisy Barajas-Manzo, Andyn Lam
Date: December 6, 2026
Course: CPSC 323 Final Project

ML-Graph Analysis
Functions to create a graph of test results for analysis

Helper functions for analysis.py:
  - plot_data:      bar chart of one model score, saved to data/
  - get_GU_to_WSU:  demo route from Gonzaga University to WSU Spokane
"""

import matplotlib.pyplot as plt
import osmnx as ox


def plot_data(data, value):
    """Bar chart of one score column (e.g. 'CV RMSE') for each model."""
    data.plot(kind="bar", x="Model", y=value, legend=False)
    plt.ylabel(value)
    plt.tight_layout()
    plt.savefig("data/modelplot_" + str(value) + ".png")
    plt.close()


def get_GU_to_WSU():
    """Find a demo route from Gonzaga University to WSU Spokane.

    NOTE: this route is chosen by SHORTEST DISTANCE using OSMnx's built-in
    shortest path, not by our A*. Our own A* search on ML-predicted travel
    times is in route_experiment.py.

    Saves a map to data/GU_to_WSU.png and the route's road segments to
    data/demo_edges.csv, and returns the route as a list of node IDs.
    """
    print("getting...")
    start_address = "502 E Boone Ave, Spokane, WA 99258"     # Gonzaga University
    end_address = "310 N Riverpoint Blvd, Spokane, WA 99202"  # WSU Spokane

    # Small road network around Gonzaga (1 km), with speeds and travel times.
    G = ox.graph_from_address(start_address, network_type="drive", dist=1000)
    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)

    # Nearest intersections to the two addresses.
    start = ox.geocoder.geocode(start_address)   # (lat, lon)
    end = ox.geocoder.geocode(end_address)
    start_node = ox.distance.nearest_nodes(G, X=start[1], Y=start[0])
    end_node = ox.distance.nearest_nodes(G, X=end[1], Y=end[0])

    route = ox.routing.shortest_path(G, start_node, end_node, weight="length")

    # Draw the route on the map and save it.
    G_proj = ox.project_graph(G, to_crs="EPSG:3857")
    ox.plot_graph_route(
        G_proj,
        route=route,
        node_size=0,
        route_color="#ff4b4b",
        route_linewidth=2,
        edge_linewidth=1,
        show=False,
        close=False,
        save=True,
        filepath="data/GU_to_WSU.png",
    )
    plt.show()

    # Save the route's road segments for the model to predict on.
    edges = ox.routing.route_to_gdf(G, route)
    edges[["length", "highway", "speed_kph", "travel_time"]].to_csv(
        "data/demo_edges.csv", index=False
    )
    return route

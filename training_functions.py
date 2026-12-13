#TODO: PRINT GRAPH OF ANALYSIS
"""
Name: Liya Tekie, Daisy, Andyn
Date: December 6, 2026
Course: CPSC 323 Final Project

ML-Graph Analysis
Functions to create a graph of test results for analysis
"""

import matplotlib.pyplot as plt 
import pandas as pd
import osmnx as os
import csv
import random
def plot_data(data, value):
    data.plot(kind='bar', x='Model', y=value)
    plt.tight_layout()
    plt.savefig('data/modelplot_' + str(value) + '.png')

def view_road(u_val,v_val):
    G = os.load_graphml("data/spokane_drive.graphml")
    edge_colors = []
    line_width = []
    vals = []
    act_length = []
    for u,v in zip(u_val, v_val):
        vals.append((u,v))
    target_vals = random.sample(vals, k=5)
    for u,v in G.edges():
        if (u,v) in target_vals:
            edge_colors.append("red")
            line_width.append(5)
            act_length.append(G.get_edge_data(u,v))
        else:
            edge_colors.append("lightgray")
            line_width.append(0.6)
    fig, ax = os.plot_graph(
    G,
    node_size=0,
    edge_color=edge_colors,
    edge_linewidth=line_width,
    show=False,
    close=False
    )
    plt.show()
    return act_length

def get_GU_to_WSU():
    print('getting...')
    G = os.graph_from_address("502 E Boone Ave, Spokane, WA 99258", network_type="drive", dist=1000)
    G = os.add_edge_speeds(G)
    G = os.add_edge_travel_times(G)
    start = os.geocode("502 E Boone Ave, Spokane, WA 99258")
    end = os.geocode("310 N Riverpoint Blvd, Spokane, WA 99202")
    start_node = os.nearest_nodes(G, X=start[1], Y=start[0])
    end_node = os.nearest_nodes(G, X=end[1], Y=end[0])
    route = os.shortest_path(G, start_node, end_node, weight="length")
    G_proj = os.project_graph(G, to_crs="EPSG:3857")
    fig, ax = os.plot_graph_route(
        G_proj,
        route=route,
        node_size=0,
        route_color="#ff4b4b",
        route_linewidth=2,
        edge_linewidth=1,
        show=False,
        close=False,
        save=True,
        filepath="data/GU_to_WSU.png"
    )
    plt.show()
    edges = os.routing.route_to_gdf(G, route)
    edges[["length", "highway", "speed_kph", "travel_time"]].to_csv(
        "data/demo_edges.csv", index=False
    )
    return (route) 
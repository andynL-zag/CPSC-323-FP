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
    plt.savefig('data/modelplot.png')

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
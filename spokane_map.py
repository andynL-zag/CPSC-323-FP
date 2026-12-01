import osmnx as ox
import matplotlib.pyplot as plt
import contextily as cx
import os

# 1. Download Spokane's drivable street network from OpenStreetMap
place = "Spokane, Washington, USA"
G = ox.graph_from_place(place, network_type="drive")

# Add speed limits (filled in by road type where missing) and travel time per road
G = ox.routing.add_edge_speeds(G)        # speed_kph on every edge
G = ox.routing.add_edge_travel_times(G)  # travel_time in seconds

# Save the graph so A* and the ML code can load it without re-downloading
os.makedirs("data", exist_ok=True)
ox.save_graphml(G, "data/spokane_drive.graphml")

# Save one row per road segment -> start of our ML feature table
edges = ox.graph_to_gdfs(G, nodes=False).reset_index()
edges[["u", "v", "length", "highway", "speed_kph", "travel_time"]].to_csv(
    "data/spokane_edges.csv", index=False
)
print(G.number_of_nodes(), "intersections,", G.number_of_edges(), "road segments")

# 2. Project the graph to Web Mercator (EPSG:3857) so it aligns with map tiles
G_proj = ox.project_graph(G, to_crs="EPSG:3857")

# 3. Plot the street network and overlay an OpenStreetMap basemap
fig, ax = ox.plot_graph(
    G_proj,
    node_size=0,
    edge_color="#ff4b4b",
    edge_linewidth=0.6,
    show=False,
    close=False
)
cx.add_basemap(ax, source=cx.providers.OpenStreetMap.Mapnik)

# # 4. Display the map window
# plt.show()

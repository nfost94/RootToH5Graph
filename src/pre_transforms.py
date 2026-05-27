import torch
from torch_geometric.transforms import KNNGraph
import torch
from torch_geometric.data import Data
from torch_cluster import radius_graph

class VariableKNNGraphConstantEdges:
    def __init__(self, cutoff_nodes=100, k_cutoff=10, num_workers=1):
        self.cutoff_nodes = cutoff_nodes
        self.k_cutoff = k_cutoff
        self.num_workers = num_workers

    def __call__(self, data):
        n = data.num_nodes
        # total desired edges (approximate, undirected graphs double edges)
        target_edges = self.cutoff_nodes * self.k_cutoff

        if n >= self.cutoff_nodes:
            k = self.k_cutoff
        else:
            k = int(round(target_edges / n))
        
        transform = KNNGraph(k=k, num_workers=self.num_workers)
        return transform(data)


class TimePositionRadiusTransform:
    def __init__(self, time_scale=0.3, radius=0.5, max_num_neighbors=64):
        """
        time_scale: multiply times so that 'speed' ~ 1 in xyz units 
                    (e.g. ns * (c/n) / meters)
        radius:     radius in the scaled (t,x,y,z) space
        """
        self.time_scale = time_scale
        self.radius = radius
        self.max_num_neighbors = max_num_neighbors

    def __call__(self, data):
        pos = data.pos  # shape (N, 4) → [t, x, y, z]
        if pos.shape[1] < 4:
            raise ValueError("pos must be [t, x, y, z]")

        # ---- Scale time to space-units ----
        t = pos[:, 0:1] * self.time_scale
        xyz = pos[:, 1:4]

        fused = torch.cat([t, xyz], dim=1)

        # ---- Radius graph in this scaled metric ----
        edge_index = radius_graph(
            fused,
            r=self.radius,
            max_num_neighbors=self.max_num_neighbors,
            loop=False,
            flow="source_to_target",
        )

        data.edge_index = edge_index
        return data
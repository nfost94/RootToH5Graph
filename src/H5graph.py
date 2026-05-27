import os.path as osp
import h5py
import torch
from torch_geometric.data import Dataset, Data

class H5GraphDataset(Dataset):
    def __init__(self, folder_path, graph_file_names=['data.h5'],
                 transforms=None, verbose=0):
        super().__init__(root=folder_path, transform=None)
        self.transforms = transforms
        self.graph_file_names = graph_file_names

        # Build list of open files
        self.h5_paths = [osp.join(self.processed_dir, fn) for fn in self.graph_file_names]
        self.files = [h5py.File(path, 'r') for path in self.h5_paths]

        # References per file
        self.file_refs = []
        for f in self.files:
            refs = {
                "x": f["x"],
                "y": f["y"],
                "edge_index": f["edge_index"],
                "node_offsets": f["node_offsetNeuralNetworks_Software/watchmal/dataset/gnn/h5_graph.pys"],
                "edge_offsets": f["edge_offsets"],
            }
            self.file_refs.append(refs)

        # Number of events per file
        self.file_event_counts = [len(refs["node_offsets"]) for refs in self.file_refs]
        self.num_graphs = sum(self.file_event_counts)

    @property
    def processed_dir(self):
        proc_dir = osp.join(self.root, 'processed')
        return proc_dir if osp.exists(proc_dir) else self.root

    def __len__(self):
        return self.num_graphs

    def __getitem__(self, idx):
        # Map global idx -> (file_idx, local_idx)
        file_idx, local_idx = self._map_index(idx)
        refs = self.file_refs[file_idx]

        # Nodes (style B)
        node_start = 0 if local_idx == 0 else refs["node_offsets"][local_idx - 1]
        node_end = refs["node_offsets"][local_idx]
        x = torch.tensor(refs["x"][node_start:node_end], dtype=torch.float32)

        # Edges (style B)
        edge_start = 0 if local_idx == 0 else refs["edge_offsets"][local_idx - 1]
        edge_end = refs["edge_offsets"][local_idx]
        edge_index = torch.tensor(refs["edge_index"][:, edge_start:edge_end], dtype=torch.long)

        # Labels (one per event)
        y = torch.as_tensor(refs["y"][local_idx])

        # Build Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        data.idx = torch.tensor([idx], dtype=torch.long)

        if self.transforms is not None:
            data = self.transforms(data.clone())

        return data

    def _map_index(self, idx):
        running = 0
        for file_idx, count in enumerate(self.file_event_counts):
            if idx < running + count:
                return file_idx, idx - running
            running += count
        raise IndexError(f"Index {idx} out of range for {self.num_graphs} graphs")

    def close(self):
        for f in self.files:
            f.close()

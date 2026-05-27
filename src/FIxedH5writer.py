import os
import h5py
import numpy as np
import uproot
import threading
import gc
from concurrent.futures import ThreadPoolExecutor

class FixedGraphWriter:
    """Writes ROOT events as fixed graphs (all PMTs) to HDF5 with optional labels."""

    def __init__(self, h5_path, tree_name="EventTree",
                 edge_path="graph_edges.npz", geom_path="geometry.npz",
                 chunk_size=2048, pre_transform=None, max_workers=10):
        self.h5_path = h5_path
        self.tree_name = tree_name
        self.chunk_size = chunk_size
        self.pre_transform = pre_transform
        self.max_workers = max_workers
        self.lock = threading.Lock()
        self.total_events = 0

        # Load fixed graph edges and node positions
        edge_data = np.load(edge_path)
        self.edge_index = edge_data["edge_index"]   # (2, num_edges)
        self.pos_array = edge_data["pos"]           # (num_nodes, 3)
        self.num_nodes = self.pos_array.shape[0]

        # Load tube numbers to map PMT IDs
        geom = np.load(geom_path)
        self.tubenos = geom["tube_no"]  # shape (num_nodes,)
        sorted_indices = np.argsort(self.tubenos)
        self.sorted_tubenos = self.tubenos[sorted_indices]
        self.tubeno_to_idx = {t: i for i, t in enumerate(self.sorted_tubenos)}

        # Initialize HDF5 file and datasets
        self.f = h5py.File(h5_path, "w")
        self.node_offsets = [0]
        self._init_datasets()

    def _init_datasets(self):
        # Node features: [time, charge, x, y, z]
        self.x_ds = self.f.create_dataset(
            "x",
            shape=(0, self.num_nodes, 5),
            maxshape=(None, self.num_nodes, 5),
            chunks=(1, self.num_nodes, 5),
            dtype=np.float32
        )

        # Fixed edges
        self.edge_index_ds = self.f.create_dataset(
            "edge_index",
            data=self.edge_index,
            dtype=np.int64
        )
       
        self.y_ds = self.f.create_dataset(
            "y",
            shape=(0, 4),
            maxshape=(None, 4),
            chunks=(1, 4),
            dtype=np.float32
        )
     
        # Node offsets (for reference if needed)
        self.node_offsets_ds = self.f.create_dataset(
            "node_offsets",
            shape=(0,),
            maxshape=(None,),
            chunks=(1,),
            dtype=np.int64
        )

    def _append_to_ds(self, ds, data, axis=0):
        old_shape = ds.shape
        new_shape = list(old_shape)
        new_shape[axis] += data.shape[axis]
        ds.resize(tuple(new_shape))
        if axis == 0:
            ds[old_shape[0]:, ...] = data
        else:
            ds[:, old_shape[1]:] = data

    def _append_event(self, x_event, y_event=None):
        # Append node features
        self._append_to_ds(self.x_ds, x_event[np.newaxis, ...], axis=0)

        # Append labels if provided
        if y_event is not None and self.y_ds is not None:
            self._append_to_ds(self.y_ds, y_event[np.newaxis, ...], axis=0)

        # Update node offsets
        self.node_offsets.append(self.node_offsets[-1] + self.num_nodes)
        self._append_to_ds(self.node_offsets_ds, np.array([self.node_offsets[-1]], dtype=np.int64), axis=0)

        self.total_events += 1

    def process_root_file(self, root_file, time_key="time", charge_key="charge",
                          pmtid_key="pmtID", label_keys=[], batch_size=5000, start=0, stop=None):
        """Process ROOT file and fill fixed graph HDF5 with batching."""
        with uproot.open(root_file, object_cache=None, array_cache=None)[self.tree_name] as tree:
            stop = stop or tree.num_entries
            all_keys = [time_key, charge_key, pmtid_key] + label_keys
            for batch_start in range(start, stop, batch_size):
                batch_stop = min(batch_start + batch_size, stop)
                data_dict = tree.arrays(expressions=all_keys,
                                        entry_start=batch_start,
                                        entry_stop=batch_stop,
                                        library="np")

                for i in range(batch_stop - batch_start):
                    # Initialize node features: zeros for time/charge, fill x,y,z from geometry
                    x_event = np.zeros((self.num_nodes, 5), dtype=np.float32)
                    x_event[:, 2:] = self.pos_array  # x,y,z

                    # Fill hits
                    pmt_ids = np.atleast_1d(data_dict[pmtid_key][i])
                    times = np.atleast_1d(data_dict[time_key][i])
                    charges = np.atleast_1d(data_dict[charge_key][i])
                    for pid, t, q in zip(pmt_ids, times, charges):
                        idx = pid - 1  # PMT IDs start from 0 and match tubeno-1
                        x_event[idx, 0] = t
                        x_event[idx, 1] = q

                
                    # Fill labels
                    y_event = None
                    if label_keys:
                        y_list = []
                        for k in label_keys:
                            val = np.atleast_1d(data_dict[k][i]).astype(np.float32)
                            if val.size == 0:
                                val = np.zeros(1, dtype=np.float32)
                            y_list.append(val.ravel())
                        y_event = np.concatenate(y_list, axis=0)
                    # Append to HDF5
                    self._append_event(x_event, y_event)

                del data_dict
                gc.collect()
                print(f"Processed entries {batch_start}-{batch_stop}, total events: {self.total_events}")

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()

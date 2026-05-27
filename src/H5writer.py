# src/RootToH5Direct.py
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import h5py
import numpy as np
import uproot
import threading
import gc
from concurrent.futures import ThreadPoolExecutor
import torch
from torch_geometric.data import Data


class RootToH5DirectWriter:
    """Directly writes ROOT events to HDF5 with buffered + threaded edge creation per-event."""

    def __init__(self, h5_path, tree_name="EventTree", chunk_size=2048, pre_transform=None, max_workers=10,n_tokens=None):
        self.h5_path = h5_path
        self.tree_name = tree_name
        self.chunk_size = chunk_size
        self.pre_transform = pre_transform
        self.max_workers = max_workers
        self.lock = threading.Lock()
        self.total_events = 0
    
        # HDF5 file
        self.f = h5py.File(h5_path, "w")

        # Datasets (initialized later)
        self.x_ds = None
        self.edge_index_ds = None
        self.y_ds = None
        self.node_offsets_ds = None
        self.edge_offsets_ds = None

        # Track cumulative offsets
        self.node_offsets = [0]
        self.edge_offsets = [0]

    def process_root_slice(self, root_file, start=0, stop=None, train_keys=[], label_keys=[], pos_keys=[], batch_size=100000):
        """Read ROOT events in batches, compute edges per event, and write to HDF5."""
        with uproot.open(root_file, object_cache=None, array_cache=None)[self.tree_name] as tree:
            stop = stop or tree.num_entries
            all_keys = list(set(train_keys + label_keys + pos_keys))
            batch_counter = 0
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                for batch_start in range(start, stop, batch_size):
                    print(f"Processing entries {batch_start} to {min(batch_start + batch_size, stop)}")
                    batch_end = min(batch_start + batch_size, stop)
                    data_dict = tree.arrays(expressions=all_keys, entry_start=batch_start, entry_stop=batch_end, library="np")
                    num_entries = len(data_dict[train_keys[0]])

                    def compute_edge(event_idx):
                        # Skip if n_hits is 0
                        if "n_hits" in data_dict and data_dict["n_hits"][event_idx] == 0:
                            return None

                        # Node features
                        x_list = [np.atleast_1d(data_dict[k][event_idx]).astype(np.float32) for k in train_keys]
                        if any(x.size == 0 for x in x_list):
                            return None
                        x_evt = np.stack(x_list, axis=1)

                        # Labels
                        y_list = []
                        for k in label_keys:
                            y_val = np.atleast_1d(data_dict[k][event_idx]).astype(np.float32)
                            if y_val.size == 0:
                                return None
                            y_list.append(y_val)
                        y_evt = np.concatenate([y.ravel() for y in y_list], axis=0)

                        # Position (optional)
                        pos_evt = None
                        if pos_keys:
                            pos_list = [np.atleast_1d(data_dict[k][event_idx]).astype(np.float32) for k in pos_keys]
                            if any(p.size == 0 for p in pos_list):
                                return None
                            pos_evt = np.stack(pos_list, axis=1)

                        # Apply transform if available
                        if self.pre_transform is not None and pos_evt is not None:
                            x_tensor = torch.from_numpy(x_evt).float()
                            pos_tensor = torch.from_numpy(pos_evt).float()
                            data = Data(x=x_tensor, pos=pos_tensor)
                            data = self.pre_transform(data)
                            edge_index_evt = data.edge_index.numpy()
                            del data  # ensure no lingering refs
                        else:
                            edge_index_evt = np.zeros((2, 0), dtype=np.int64)

                        return x_evt, y_evt, edge_index_evt

                    # Compute edges in parallel
                    results = list(executor.map(compute_edge, range(num_entries)))

                    # Filter out None entries
                    results = [r for r in results if r is not None]
                    if not results:
                        continue

                    # Accumulate batch
                    x_cum, y_cum, edge_cum = [], [], []
                    for x_evt, y_evt, edge_index_evt in results:
                        x_cum.append(x_evt)
                        y_cum.append(y_evt)

                        # Update per-event offsets
                        self.node_offsets.append(self.node_offsets[-1] + x_evt.shape[0])
                        self.edge_offsets.append(self.edge_offsets[-1] + edge_index_evt.shape[1])
                        edge_cum.append(edge_index_evt)

                    # Concatenate arrays for HDF5
                    x_batch = np.concatenate(x_cum, axis=0)
                    y_batch = np.stack(y_cum, axis=0)
                    edge_batch = np.concatenate(edge_cum, axis=1) if edge_cum else np.zeros((2, 0), dtype=np.int64)

                    # Append batch to HDF5
                    self._append_batch(x_batch, y_batch, edge_batch)

                    # Reset offset lists to prevent memory buildup
                    self.node_offsets = [self.node_offsets[-1]]
                    self.edge_offsets = [self.edge_offsets[-1]]

                    #batch_counter += 1
                    #if batch_counter % 10 == 0:
                    '''print("Flushing and reopening HDF5 file to release memory...")
                        self.f.flush()
                        self.f.close()
                        self.f = h5py.File(self.h5_path, "a")
                        # Reassign dataset handles
                        self.x_ds = self.f["x"]
                        self.y_ds = self.f["y"]
                        self.edge_index_ds = self.f["edge_index"]`
                        self.node_offsets_ds = self.f["node_offsets"]
                        self.edge_offsets_ds = self.f["edge_offsets"]'''

                    print(f"  Wrote {len(y_cum)} events, total so far: {self.total_events}")

                    # Clean memory
                    del data_dict, results, x_cum, y_cum, edge_cum, x_batch, y_batch, edge_batch
                    gc.collect()

    def _append_batch(self, x_batch, y_batch, edge_batch):
        if y_batch.ndim == 3 and y_batch.shape[1] == 1:
            y_batch = np.squeeze(y_batch, axis=1)

        # Init datasets if first batch
        if self.x_ds is None:
            
            self._init_datasets(x_batch, y_batch, edge_batch)
        else:

            self._append_to_ds(self.x_ds, x_batch, axis=0)
            self._append_to_ds(self.y_ds, y_batch, axis=0)
            self._append_to_ds(self.edge_index_ds, edge_batch, axis=1)

            # Append offsets here
            self._append_to_ds(
                self.node_offsets_ds,
                np.array(self.node_offsets[-len(y_batch):], dtype=np.int64),
                axis=0,
            )
            self._append_to_ds(
                self.edge_offsets_ds,
                np.array(self.edge_offsets[-len(y_batch):], dtype=np.int64),
                axis=0,
            )

        self.total_events += y_batch.shape[0]
        print(f"Total events after append: {self.total_events}")
        print("=======================\n")

    def _init_datasets(self, x_array, y_array, edge_array):
        if y_array.ndim == 3 and y_array.shape[1] == 1:
            y_array = y_array[:, 0, :]  # flatten singleton dimension

        n_nodes, n_features = x_array.shape
        n_events, n_labels = y_array.shape
        n_edges = edge_array.shape[1] if edge_array.size > 0 else 0

        # Choose a compression algorithm, e.g., gzip level 4
        compression_opts = {}

        self.x_ds = self.f.create_dataset(
            "x",
            data=x_array,
            maxshape=(None, n_features),
            chunks=(min(self.chunk_size, n_nodes), n_features),
            **compression_opts
        )
        self.y_ds = self.f.create_dataset(
            "y",
            data=y_array,
            maxshape=(None, n_labels),
            chunks=(min(self.chunk_size, n_events), n_labels),
            **compression_opts
        )
        self.edge_index_ds = self.f.create_dataset(
            "edge_index",
            data=edge_array,
            maxshape=(2, None),
            chunks=(2, max(1, min(self.chunk_size, n_edges))),
            **compression_opts
        )

        self.node_offsets_ds = self.f.create_dataset(
            "node_offsets",
            data=np.array(self.node_offsets[1:], dtype=np.int64),
            maxshape=(None,),
            chunks=(max(1, len(self.node_offsets) - 1),),
            **compression_opts
        )
        self.edge_offsets_ds = self.f.create_dataset(
            "edge_offsets",
            data=np.array(self.edge_offsets[1:], dtype=np.int64),
            maxshape=(None,),
            chunks=(max(1, len(self.edge_offsets) - 1),),
            **compression_opts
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

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()

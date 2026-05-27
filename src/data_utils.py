import numpy as np
import pprint
import awkward as ak

import uproot
import torch


class TriggerError(Exception):
    """Custom exception raised when a trigger threshold is exceeded."""
    def __init__(self, message):
        super().__init__(message)


class RootInterfaceAwkward:
    def __init__(self, verbose=0):
        self.verbose = verbose

    def extract_batches(self, file_path, tree_name, keys, step_size=1000, entry_stop=None):
        """
        Iterator (yield like) qui lit les données du fichier ROOT par batch.
        Lecture classique, une clé -> un array (pas de zip).
        """
        
        print(f"[RootInterfaceAwkward] Lecture par batches")

        if self.verbose > 0:
            print(f"  - File : {file_path}")
            print(f"  - Tree : {tree_name}")
            print(f"  - Keys (all): {keys}")
            print(f"  - Step size : {step_size}")
            if entry_stop:
                print(f"  - Max entries : {entry_stop}")
            print(f"\n\n")

        pattern = f"{file_path}:{tree_name}"

        for batch in uproot.iterate(
            pattern,          # Which tree to fetch
            expressions=keys, # Names of TBranches or aliases to convert to arrays 
            step_size=step_size, # Also possible to use something like "100 MB"
            entry_stop=entry_stop,
            library="ak",
            how=None,  # pas de zip
        ):

            yield batch


def stack_data_per_attribute(torch_dict, keys, event_idx):

    attr_list = []
    for key in keys:
        offsets, key_flat_data, _ = torch_dict[key]        
        
        # which index to fetch in offsets for this event
        start_index = offsets[event_idx].item()
        end_index = offsets[event_idx + 1].item()

        attr_list.append(key_flat_data[start_index:end_index])
    
    return torch.stack(attr_list, dim=1)


def awkward_to_torch(record, keys):

    arrays  = [ record[k] for k in keys ] # List of ak.Array
    # print(f"Len arrays : {len(arrays)}")

    if len(keys) > 1:
        array_length = len(arrays[0])
        awk_concat_array = ak.concatenate(arrays, axis=0)
        torch_data = ak.to_torch(awk_concat_array)
        torch_data = torch_data.view(array_length, -1)
    
        # print(f"Len array : {array_length}")
        # print(f"torch dim, size : {torch_data.dim(), torch_data.shape}")
        # print(f"torch dim, size : {torch_data.dim(), torch_data.shape}")
    
        return torch_data
    
    return ak.to_torch(arrays)

def convert_from_keys(data_dict, keys, indices):
    """
    This function converts data from data_dict into a list of torch tensors.

    data_dict (list) : contains num_entries < total_num_entries (num_entries in the entire root file)
    based on the processing_batch_size parameter. Each element in the list is a dict containing all_keys (from extract_batches)

    grouped : list of dicts, len is len(keys). Basically a re-ordering of data_dict based on the keys argument 
    of this function.
    
    """
    grouped = [data_dict[key][indices] for key in keys]  
    
    print(len(data_dict))
    print(f"Grouped shape : {len(grouped)}")

    final_features = []
    for event in zip(*grouped):  # zip événement par événement. Supposing all keys have same length (inside one event)
        try:
            arrays = [ak.to_numpy(col) for col in event]
            stacked = np.stack(arrays, axis=1)
            final_features.append(torch.from_numpy(stacked).float())
        except Exception as e:
            raise ValueError(f"[convert_from_keys] Failed at event{event} with error: {e}")
    
    return final_features


def get_global_minmax_all_files(file_paths, tree_name, keys, nb_datapoints=1e9, step_size=1000):
    """Calcule les min/max globaux pour plusieurs fichiers ROOT"""
    import uproot
    import awkward as ak

    min_dict = {k: float("inf") for k in keys}
    max_dict = {k: float("-inf") for k in keys}

    for file_path in file_paths:
        pattern = f"{file_path}:{tree_name}"
        for batch in uproot.iterate(pattern, expressions=keys, step_size=step_size, library="ak", entry_stop=nb_datapoints):
            for k in keys:
                try:
                    flat = ak.flatten(batch[k], axis=None)
                    min_val = float(ak.min(flat))
                    max_val = float(ak.max(flat))
                    min_dict[k] = min(min_dict[k], min_val)
                    max_dict[k] = max(max_dict[k], max_val)
                except Exception as e:
                    print(f"[get_global_minmax_all_files] ⚠️ Problème avec '{k}' dans {file_path} : {e}")

    return min_dict, max_dict

#!/usr/bin/env python3
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
import functools
print = functools.partial(print, flush=True)
from datetime import datetime
from omegaconf import DictConfig, OmegaConf
import hydra
import pprint
from hydra.utils import instantiate

from src.H5writer import RootToH5DirectWriter
from src.FIxedH5writer import FixedGraphWriter

@hydra.main(config_path="custom_configs", config_name="classification", version_base="1.3")
def main(config: DictConfig):
    start_time = datetime.now()
    print(f"\n--- Global program starting at {start_time} ---\n")

    cfg = OmegaConf.to_container(config, resolve=True)
    print(pprint.pformat(cfg, indent=2), end="\n\n")

    # Setup
    nb_datapoints = cfg.get('nb_datapoints', 100_000_000)
    start_point = cfg.get('entry_offset', 0)
    h5_path = cfg["save"]["hdf5_path"]
    pre_transform_cfg = cfg.get('pre_transform', None)
    pre_transform = instantiate(pre_transform_cfg) if pre_transform_cfg is not None else None

    os.makedirs(os.path.dirname(h5_path), exist_ok=True)

    # Choose writer
    use_fixed_graph = cfg.get('root_to_h5', {}).get('fixed_graph', False)
    if use_fixed_graph:
        writer = FixedGraphWriter(
            h5_path=h5_path,
            tree_name=cfg['root_to_h5']['tree_name'],
            edge_path=cfg['root_to_h5'].get('graph_edge_path', 'graph_edges.npz'),
            geom_path=cfg['root_to_h5'].get('geom_path', 'geometry.npz'),
            pre_transform=pre_transform
        )
    else:
        # Inside the else branch (RootToH5DirectWriter)
        writer = RootToH5DirectWriter(
            h5_path=h5_path,
            tree_name=cfg['root_to_h5']['tree_name'],
            pre_transform=pre_transform,
            n_tokens=cfg['root_to_h5'].get('n_tokens', 128))

    graph_making_start = datetime.now()
    print(f"\n--- Writing ROOT files to HDF5 starting at {graph_making_start} ---\n")

    for file_name in cfg['root_file_names']:
        file_path = os.path.join(cfg['root_folder_path'], file_name)
        print(f"\nProcessing file: {file_path}")

        if use_fixed_graph:
            # FixedGraphWriter uses its own method
            print("Using Fixed")
            writer.process_root_file(root_file=file_path,
                                    start=start_point,
                                    stop=nb_datapoints,
                                     time_key=cfg['root_to_h5'].get('time_key', 'time'),
                                     charge_key=cfg['root_to_h5'].get('charge_key', 'charge'),
                                     pmtid_key=cfg['root_to_h5'].get('pmtid_key', 'pmtID'),
                                     label_keys=cfg['root_to_h5']['label_keys'],)
        else:
            # Original writer
            writer.process_root_slice(
                root_file=file_path,
                start=start_point,
                stop=nb_datapoints,
                train_keys=cfg['root_to_h5']['train_keys'],
                label_keys=cfg['root_to_h5']['label_keys'],
                pos_keys=cfg['root_to_h5'].get('pos_keys', [])
            )

    writer.close(),
    

    print(f"\nDone writing HDF5 in {datetime.now() - graph_making_start}")
    print(f"Saved data to {h5_path}")
    print(f"\nTotal runtime: {datetime.now() - start_time}")


if __name__ == "__main__":
    main()

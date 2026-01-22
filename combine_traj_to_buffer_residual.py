import argparse
import cv2
import pickle
import numpy as np
from tqdm import tqdm
from typing import Any, List, Union

from pathlib import Path
from robobuf.buffers import ObsWrapper, Transition, ReplayBuffer
import json

#import pytorch3d.transforms as pt
import torch
import numpy as np
import functools
import h5py
from scipy.spatial.transform import Rotation as R

# def eef_pose_to_state(T, gripper):
#     # Extract translation
#     x, y, z = T[:3, 3]
    
#     # Extract rotation matrix and convert to quaternion
#     rotation_matrix = T[:3, :3]
#     quat = R.from_matrix(rotation_matrix).as_quat()  # Returns [qx, qy, qz, qw]
    
#     # Concatenate into final state
#     eef_state = np.concatenate(([x, y, z], quat, [gripper]))
#     return eef_state

def extract_traj_from_hdf5(demo, intervention_labels, residual_actions):
    # For example, a dataset containing an array of dict-like steps
    obs = demo['obs']
    traj_list = []
    intervention_idx = 0
    for i in range(len(demo["actions"])):
        if intervention_labels is not None and intervention_labels[i] == 1:
        # eef_state = eef_pose_to_state(data['ee_states'][i].reshape(4,4).T, data["gripper_states"][i])
            eef_state = np.concatenate((obs["robot0_eef_pos"][i], obs["robot0_eef_quat"][i], obs["robot0_gripper_qpos"][i]))
            state = {"cam_0": obs["agentview_image"][i],
                "cam_1": obs["robot0_eye_in_hand_image"][i],
                "state": eef_state,
                "joint_state": obs["robot0_joint_pos"][i]}
            traj_list.append([state, residual_actions[intervention_idx], demo["actions"][i]])
            intervention_idx += 1
    return [traj_list]

def convert_trajectories(
    hdf5_files: List[Path], output_path: Path, image_postprocess: Any = None
):
    """
    Combine individual pickle trajectories into a single buffer
    """
    print(f"Working with {len(hdf5_files)} files and saving to {output_path}")

    out_buffer = None
    all_acs = []
    all_obs = []
    all_base_acs = []

    for file in tqdm(hdf5_files, total=len(hdf5_files)):
        with h5py.File(file, "r") as f:
            # Assuming each file contains a trajectory dataset
            # You need to adjust this based on your HDF5 structure
            data = f['data']
            all_demo_names = list(data.keys())
            for demo_name in all_demo_names:
                print(f"Processing demo {demo_name} in file {file}")
                labels = f["data/{}/intervention_labels".format(demo_name)][()] if "intervention_labels" in f["data/{}".format(demo_name)] else None
                residual_actions = f["data/{}/residual_actions".format(demo_name)][()] if "residual_actions" in f["data/{}".format(demo_name)] else None
                traj_data = extract_traj_from_hdf5(data[demo_name], labels, residual_actions)
                traj_buffer = ReplayBuffer.load_traj_list(traj_data)
                if out_buffer:
                    out_buffer.append_traj_list(traj_buffer.to_traj_list())
                else:
                    out_buffer = traj_buffer
    
    new_traj_list = []
    for old_traj in tqdm(
        out_buffer.to_traj_list(),
        desc="Processing stats",
        total=len(out_buffer._traj_starts),
    ):
        for i, (old_obs, action, base_action) in enumerate(old_traj):
            all_obs.append(old_obs['state'])
            # delta pos, axis angle delta, gripper
            all_acs.append(action)
            all_base_acs.append(base_action)

    all_acs_arr = np.array(all_acs)
    max_ac = np.max(all_acs_arr.copy(), axis=0)
    min_ac = np.min(all_acs_arr.copy(), axis=0)
    all_obs_arr = np.array(all_obs)
    max_ob = np.max(all_obs_arr.copy(), axis=0)
    min_ob = np.min(all_obs_arr.copy(), axis=0)
    all_base_acs_arr = np.array(all_base_acs)
    max_base_ac = np.max(all_base_acs_arr.copy(), axis=0)
    min_base_ac = np.min(all_base_acs_arr.copy(), axis=0)

    for old_traj in tqdm(
        out_buffer.to_traj_list(),
        desc="Postprocessing",
        total=len(out_buffer._traj_starts),
    ):
        new_traj = ReplayBuffer()
        isFirst = True
        for i, (new_obs, action, base_action) in enumerate(old_traj):
            
            orig_obs = new_obs['state'] 
            new_obs['state'] = (new_obs['state'] - min_ob)/(max_ob-min_ob)
            new_obs['state'] = new_obs['state']*2 - 1
            new_obs['state'][3:7] = orig_obs[3:7]
            action = (action - min_ac)/(max_ac-min_ac)
            action = action*2 - 1
            base_action = (base_action - min_base_ac)/(max_base_ac-min_base_ac)
            base_action = base_action*2 - 1
            
            new_traj.add(
                Transition(ObsWrapper(new_obs), action, base_action),
                is_first=(isFirst),
            )
            isFirst = False
        new_traj_list += new_traj.to_traj_list()
    out_buffer = ReplayBuffer.load_traj_list(new_traj_list)
    
    traj_list = out_buffer.to_traj_list()
    num_traj = len(traj_list[0])

    ob_dict={'maximum':list(max_ob), 'minimum':list(min_ob)}
    ac_dict={'maximum':list(max_ac), 'minimum':list(min_ac)}
    base_ac_dict={'maximum':list(max_base_ac), 'minimum':list(min_base_ac)}
    print(traj_list[0][-1][0]['state'])
    # for i in range(num_traj):
    #     assert np.max(traj_list[0][i][0]['state']) <= 1        
    #     assert np.min(traj_list[0][i][0]['state']) >= -1 
    #     assert np.min(traj_list[0][i][1]) >= -1
    #     assert np.max(traj_list[0][i][1]) <= 1


    for k in ac_dict:
        ac_dict[k] = list(ac_dict[k])
        ob_dict[k] = list(ob_dict[k])
        base_ac_dict[k] = list(base_ac_dict[k])
    ac_output_path = output_path.parent / "ac_norm.json"
    ob_output_path = output_path.parent / "ob_norm.json"
    base_ac_output_path = output_path.parent / "base_ac_norm.json"
    with open(ac_output_path, 'w') as f:
        json.dump(ac_dict, f)
    with open(ob_output_path, 'w') as f:
        json.dump(ob_dict, f)
    with open(base_ac_output_path, 'w') as f:
        json.dump(base_ac_dict, f)

    print(output_path)
    with open(output_path, "wb") as f:
        pickle.dump(traj_list, f)
    print(
        f"Saved {len(out_buffer._traj_starts)} trajectories with {len(out_buffer)} transitions total to {output_path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hdf5-files",
        nargs="+",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
    )

    args = parser.parse_args()

    demo_type = "real_data"
    image_postprocess = None

    # traj_dir = Path(args.root_dir)
    # hdf5_files = []    
    # hdf5_files.extend(Path(traj_dir).glob("*image.hdf5"))
    hdf5_files = [Path(f) for f in args.hdf5_files]

    output_path = Path(
        args.output_dir,
        "buffers",
        "buffer.pkl",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    convert_trajectories(hdf5_files, output_path)


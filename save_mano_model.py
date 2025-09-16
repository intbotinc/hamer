import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from smplx import MANO


def rotmat_to_rotvec(rotmat: np.ndarray) -> np.ndarray:
    rot = R.from_matrix(rotmat)
    return rot.as_rotvec()


def save_mano_model(
    betas: np.ndarray | torch.Tensor,
    global_orient: np.ndarray | torch.Tensor,
    hand_pose: np.ndarray | torch.Tensor,
    transl: np.ndarray | torch.Tensor,
    save_path: str,
    body_model_dir: str,
    from_mano_layer: bool = False,
):
    if isinstance(betas, torch.Tensor):
        betas = betas.detach().cpu().numpy()
    betas = betas.reshape(1, -1)
    assert betas.shape[1] == 10, f"betas should have shape (1, 10), got {betas.shape}"

    if isinstance(global_orient, torch.Tensor):
        global_orient = global_orient.detach().cpu().numpy()
    global_orient = rotmat_to_rotvec(global_orient) if global_orient.shape[-2:] == (3, 3) else global_orient
    global_orient = global_orient.reshape(1, -1)
    assert global_orient.shape[1] == 3, f"global_orient should have shape (1, 3), got {global_orient.shape}"

    if isinstance(hand_pose, torch.Tensor):
        hand_pose = hand_pose.detach().cpu().numpy()
    hand_pose = rotmat_to_rotvec(hand_pose) if hand_pose.shape[-2:] == (3, 3) else hand_pose
    hand_pose = hand_pose.reshape(1, -1)
    assert hand_pose.shape[1] == 45, f"hand_pose should have shape (1, 45), got {hand_pose.shape}"

    if isinstance(transl, torch.Tensor):
        transl = transl.detach().cpu().numpy()
    transl = transl.reshape(1, -1)
    assert transl.shape[1] == 3, f"transl should have shape (1, 3), got {transl.shape}"

    if from_mano_layer:
        mano = MANO(model_path=body_model_dir, is_rhand=True, use_pca=False, num_betas=10)
        pose_mean = mano.pose_mean.detach().cpu().numpy().reshape(1, -1)
        global_orient -= pose_mean[:, :3]
        hand_pose -= pose_mean[:, 3:]
    
    params = {
        "betas": betas.astype(np.float32),
        "global_orient": global_orient.astype(np.float32),
        "hand_pose": hand_pose.astype(np.float32),
        "transl": transl.astype(np.float32),
    }

    np.savez(save_path, **params)


if __name__ == "__main__":
    rotmat = R.from_euler("xyz", [45, 0, 0], degrees=True).as_matrix().reshape(1, 3, 3)
    rotmat = np.concatenate([rotmat, rotmat], axis=0)
    rotvec = rotmat_to_rotvec(rotmat)
    print("rotvec", rotvec, rotvec.shape)
    rotmat_recon = R.from_rotvec(rotvec).as_matrix()
    assert np.allclose(rotmat, rotmat_recon)

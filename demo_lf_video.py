import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from hamer.configs import CACHE_DIR_HAMER
from hamer.datasets.vitdet_dataset import DEFAULT_MEAN, DEFAULT_STD, ViTDetDataset
from hamer.models import DEFAULT_CHECKPOINT, HAMER, download_models, load_hamer
from hamer.utils import recursive_to
from hamer.utils.renderer import Renderer, cam_crop_to_full
from vitpose_model import ViTPoseModel

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)


def main():
    parser = argparse.ArgumentParser(description="HaMeR demo code")
    parser.add_argument(
        "--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to pretrained model checkpoint"
    )
    parser.add_argument("--inp_video", type=str, required=True, help="Path to input video")
    parser.add_argument("--out_folder", type=str, default="demo_out", help="Output folder to save rendered results")
    parser.add_argument(
        "--side_view", dest="side_view", action="store_true", default=False, help="If set, render side view also"
    )
    parser.add_argument(
        "--full_frame",
        dest="full_frame",
        action="store_true",
        default=True,
        help="If set, render all people together also",
    )
    parser.add_argument(
        "--save_mesh", dest="save_mesh", action="store_true", default=False, help="If set, save meshes to disk also"
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for inference/fitting")
    parser.add_argument("--rescale_factor", type=float, default=2.0, help="Factor for padding the bbox")
    parser.add_argument(
        "--body_detector",
        type=str,
        default="vitdet",
        choices=["vitdet", "regnety"],
        help="Using regnety improves runtime and reduces memory",
    )
    parser.add_argument("--start", type=int, default=0, help="Starting frame id")
    parser.add_argument("--end", type=int, default=-1, help="Ending frame id")
    parser.add_argument("--step", type=int, default=1, help="Process every N frames")

    args = parser.parse_args()
    inp_video = Path(args.inp_video)
    out_folder = Path(args.out_folder) / inp_video.stem
    out_folder.mkdir(parents=True, exist_ok=True)

    # Download and load checkpoints
    model, model_cfg = load_hamer(args.checkpoint)

    # Setup HaMeR model
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model.eval()

    # Load detector
    from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy

    if args.body_detector == "vitdet":
        from detectron2.config import LazyConfig

        import hamer

        cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
        detector = DefaultPredictor_Lazy(detectron2_cfg)
    elif args.body_detector == "regnety":
        from detectron2 import model_zoo
        from detectron2.config import get_cfg

        detectron2_cfg = model_zoo.get_config("new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py", trained=True)
        detectron2_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
        detectron2_cfg.model.roi_heads.box_predictor.test_nms_thresh = 0.4
        detector = DefaultPredictor_Lazy(detectron2_cfg)

    # keypoint detector
    cpm = ViTPoseModel(device)

    # Setup the renderer
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    # Iterate over all frames in the video
    vidcap = cv2.VideoCapture(str(inp_video))
    total_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vidcap.get(cv2.CAP_PROP_FPS)
    print(f"Video {inp_video} with {total_frames} frames at {fps} Hz")
    start, end, step = int(args.start), int(args.end), int(args.step)
    if end <= -1:
        end = total_frames
    end = min(end, total_frames)
    print(f"Start frame: {start}, End frame: {end}, Step: {step}")
    assert start >= 0 and start < end and end <= total_frames and step > 0
    for frame_id in range(end):
        succ, img_cv2 = vidcap.read()
        if not succ:
            break
        if frame_id < start or (frame_id - start) % step != 0:
            continue
        tic = time.perf_counter()
        # Detect humans in image
        det_out = detector(img_cv2)
        img = img_cv2.copy()[:, :, ::-1]

        det_instances = det_out["instances"]
        valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
        pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
        pred_scores = det_instances.scores[valid_idx].cpu().numpy()
        _area = (pred_bboxes[:, 2] - pred_bboxes[:, 0]) * (pred_bboxes[:, 3] - pred_bboxes[:, 1])
        _area_max_idx = np.argmax(_area.reshape(-1))
        pred_bboxes = pred_bboxes[_area_max_idx : _area_max_idx + 1]  # Use only the largest detection
        pred_scores = pred_scores[_area_max_idx : _area_max_idx + 1]

        # Detect human keypoints for each person
        vitposes_out = cpm.predict_pose(
            img,
            [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
        )

        bboxes = []
        is_right = []

        # Use hands based on hand keypoint detections
        for vitposes in vitposes_out:
            left_hand_keyp = vitposes["keypoints"][-42:-21]
            right_hand_keyp = vitposes["keypoints"][-21:]

            # Rejecting not confident detections
            keyp = left_hand_keyp
            valid = keyp[:, 2] > 0.75
            if sum(valid) > 8:
                bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                bboxes.append(bbox)
                is_right.append(0)
            else:
                print(f"Frame {frame_id}: No left hand detected")
            keyp = right_hand_keyp
            valid = keyp[:, 2] > 0.75
            if sum(valid) > 8:
                bbox = [keyp[valid, 0].min(), keyp[valid, 1].min(), keyp[valid, 0].max(), keyp[valid, 1].max()]
                bboxes.append(bbox)
                is_right.append(1)
            else:
                print(f"Frame {frame_id}: No right hand detected")
            
        if len(bboxes) == 0:
            continue
        print(f"Frame {frame_id}: Detected {len(bboxes)} hands")

        boxes = np.stack(bboxes)
        right = np.stack(is_right)

        # Run reconstruction on all detected hands
        dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=args.rescale_factor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

        all_verts = []
        all_cam_t = []
        all_right = []

        for batch in dataloader:
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = model(batch)

            multiplier = 2 * batch["right"] - 1
            pred_cam = out["pred_cam"]
            pred_cam[:, 1] = multiplier * pred_cam[:, 1]
            box_center = batch["box_center"].float()
            box_size = batch["box_size"].float()
            img_size = batch["img_size"].float()
            multiplier = 2 * batch["right"] - 1
            scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
            pred_cam_t_full = (
                cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()
            )

            toc = time.perf_counter()
            print("=" * 10 + f"\nProcessing frame#{frame_id}: time {toc - tic:.4f} sec")
            # Render the result
            batch_size = batch["img"].shape[0]
            for n in range(batch_size):
                img_fn = f"{frame_id:04d}"
                white_img = (torch.ones_like(batch["img"][n]).cpu() - DEFAULT_MEAN[:, None, None] / 255) / (
                    DEFAULT_STD[:, None, None] / 255
                )
                input_patch = batch["img"][n].cpu() * (DEFAULT_STD[:, None, None] / 255) + (
                    DEFAULT_MEAN[:, None, None] / 255
                )
                input_patch = input_patch.permute(1, 2, 0).numpy()

                regression_img = renderer(
                    out["pred_vertices"][n].detach().cpu().numpy(),
                    out["pred_cam_t"][n].detach().cpu().numpy(),
                    batch["img"][n],
                    mesh_base_color=LIGHT_BLUE,
                    scene_bg_color=(1, 1, 1),
                )

                if args.side_view:
                    side_img = renderer(
                        out["pred_vertices"][n].detach().cpu().numpy(),
                        out["pred_cam_t"][n].detach().cpu().numpy(),
                        white_img,
                        mesh_base_color=LIGHT_BLUE,
                        scene_bg_color=(1, 1, 1),
                        side_view=True,
                    )
                    final_img = np.concatenate([input_patch, regression_img, side_img], axis=1)
                else:
                    final_img = np.concatenate([input_patch, regression_img], axis=1)

                from save_mano_model import save_mano_model

                betas = out["pred_mano_params"]["betas"][n].detach().cpu().numpy()
                global_orient = out["pred_mano_params"]["global_orient"][n].detach().cpu().numpy()
                hand_pose = out["pred_mano_params"]["hand_pose"][n].detach().cpu().numpy()
                transl = out["pred_cam"][n].detach().cpu().numpy()
                side = "right" if batch["right"][n] else "left"
                save_filename = out_folder / f"{img_fn}_{side}.npz"
                save_mano_model(
                    betas=betas,
                    global_orient=global_orient,
                    hand_pose=hand_pose,
                    transl=transl,
                    save_path=save_filename,
                    body_model_dir=os.path.join(CACHE_DIR_HAMER, "data", "mano"),
                    from_mano_layer=True,
                )

                cv2.imwrite(str(save_filename.with_suffix(".png")), 255 * final_img[:, :, ::-1])

                # Add all verts and cams to list
                verts = out["pred_vertices"][n].detach().cpu().numpy()
                is_right = batch["right"][n].cpu().numpy()
                verts[:, 0] = (2 * is_right - 1) * verts[:, 0]
                cam_t = pred_cam_t_full[n]
                all_verts.append(verts)
                all_cam_t.append(cam_t)
                all_right.append(is_right)

                # Save all meshes to disk
                if args.save_mesh:
                    camera_translation = cam_t.copy()
                    tmesh = renderer.vertices_to_trimesh(verts, camera_translation, LIGHT_BLUE, is_right=is_right)
                    tmesh.export(save_filename.with_suffix(".obj"))

        # Render front view
        if args.full_frame and len(all_verts) > 0:
            misc_args = dict(
                mesh_base_color=LIGHT_BLUE,
                scene_bg_color=(1, 1, 1),
                focal_length=scaled_focal_length,
            )
            cam_view = renderer.render_rgba_multiple(
                all_verts, cam_t=all_cam_t, render_res=img_size[n], is_right=all_right, **misc_args
            )

            # Overlay image
            input_img = img_cv2.astype(np.float32)[:, :, ::-1] / 255.0
            input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)  # Add alpha channel
            input_img_overlay = input_img[:, :, :3] * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]

            cv2.imwrite(str(save_filename.with_name(f"{img_fn}_all.jpg")), 255 * input_img_overlay[:, :, ::-1])


if __name__ == "__main__":
    main()

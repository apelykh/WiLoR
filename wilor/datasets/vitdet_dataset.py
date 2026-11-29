from typing import Dict, Optional

import cv2
import numpy as np
from skimage.filters import gaussian
from yacs.config import CfgNode
import torch

from .utils import (convert_cvimg_to_tensor,
                    expand_to_aspect_ratio,
                    generate_image_patch_cv2)

DEFAULT_MEAN = 255. * np.array([0.485, 0.456, 0.406])
DEFAULT_STD = 255. * np.array([0.229, 0.224, 0.225])

class ViTDetDataset(torch.utils.data.Dataset):
    """Inference dataset yielding one normalised hand patch per detection box.

    Args:
        cfg: Model config.
        img_cv2: Either a single BGR image (H, W, C) shared by all boxes, or a sequence of
            BGR images; then ``img_idx`` gives, for every box, the index into ``img_cv2``.
        boxes: (N, 4) detection boxes (x1, y1, x2, y2) in pixels.
        right: (N,) handedness, 1 = right, 0 = left (left hands are flipped).
        rescale_factor: Box padding factor.
        fp16: Return half-precision patches.
        img_idx: (N,) image index per box, required when ``img_cv2`` is a sequence.
    """

    def __init__(self,
                 cfg: CfgNode,
                 img_cv2,
                 boxes: np.array,
                 right: np.array,
                 rescale_factor=2.5,
                 train: bool = False,
                 fp16: bool = False,
                 img_idx: Optional[np.array] = None,
                 **kwargs):
        super().__init__()
        assert train == False, "ViTDetDataset is only for inference"
        self.cfg = cfg
        self.fp16 = fp16
        self.train = train
        self.img_size = cfg.MODEL.IMAGE_SIZE
        self.mean = 255. * np.array(self.cfg.MODEL.IMAGE_MEAN)
        self.std = 255. * np.array(self.cfg.MODEL.IMAGE_STD)

        if isinstance(img_cv2, np.ndarray) and img_cv2.ndim == 3:
            self.images = [img_cv2]
            self.img_idx = np.zeros(len(boxes), dtype=np.int64)
        else:
            assert img_idx is not None, "img_idx is required when passing several images"
            self.images = img_cv2
            self.img_idx = np.asarray(img_idx, dtype=np.int64)
        assert len(self.img_idx) == len(boxes)

        # Preprocess annotations
        boxes = boxes.astype(np.float32)
        self.center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
        self.scale = rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
        self.personid = np.arange(len(boxes), dtype=np.int32)
        self.right = right.astype(np.float32)

    def __len__(self) -> int:
        return len(self.personid)

    def __getitem__(self, idx: int) -> Dict[str, np.array]:
        center_x, center_y = self.center[idx]

        scale = self.scale[idx]
        BBOX_SHAPE = self.cfg.MODEL.get('BBOX_SHAPE', None)
        bbox_size = expand_to_aspect_ratio(scale*200, target_aspect_ratio=BBOX_SHAPE).max()

        patch_width = patch_height = self.img_size

        right = self.right[idx].copy()
        flip = right == 0

        full_img = self.images[self.img_idx[idx]]
        img_h, img_w = full_img.shape[:2]

        # Blur to avoid aliasing when downsampling a large box
        downsampling_factor = (bbox_size * 1.0) / patch_width / 2.0
        sigma = (downsampling_factor - 1) / 2 if downsampling_factor > 1.1 else 0.0

        # Only the box region (+ bilinear and blur support) affects the patch: crop it
        # first. Identical to blurring the full image (same 'nearest' mode at true image
        # borders), but much faster for small boxes.
        margin = int(4.0 * sigma + 0.5) + 2  # skimage gaussian truncate=4.0
        x0 = max(int(np.floor(center_x - bbox_size / 2)) - margin, 0)
        y0 = max(int(np.floor(center_y - bbox_size / 2)) - margin, 0)
        x1 = min(int(np.ceil(center_x + bbox_size / 2)) + margin + 1, img_w)
        y1 = min(int(np.ceil(center_y + bbox_size / 2)) + margin + 1, img_h)
        if x1 <= x0 or y1 <= y0:  # box fully outside the image
            x0, y0, x1, y1 = 0, 0, img_w, img_h
        cvimg = full_img[y0:y1, x0:x1]
        if sigma > 0:
            cvimg = gaussian(cvimg, sigma=sigma, channel_axis=2, preserve_range=True)

        img_patch_cv, trans = generate_image_patch_cv2(cvimg,
                                                    center_x - x0, center_y - y0,
                                                    bbox_size, bbox_size,
                                                    patch_width, patch_height,
                                                    flip, 1.0, 0,
                                                    border_mode=cv2.BORDER_CONSTANT)
        img_patch_cv = img_patch_cv[:, :, ::-1]
        img_patch = convert_cvimg_to_tensor(img_patch_cv)

        # apply normalization
        for n_c in range(min(full_img.shape[2], 3)):
            img_patch[n_c, :, :] = (img_patch[n_c, :, :] - self.mean[n_c]) / self.std[n_c]

        if self.fp16:
            img_patch = torch.from_numpy(img_patch).half()

        item = {
            'img': img_patch,
            'personid': int(self.personid[idx]),
        }
        item['box_center'] = self.center[idx].copy()
        item['box_size'] = bbox_size
        item['img_size'] = 1.0 * np.array([img_w, img_h])
        item['right'] = self.right[idx].copy()
        return item

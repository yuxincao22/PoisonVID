import cv2
import numpy as np
import torch
import torch.nn.functional as F


def clip_preprocess_torch(images, size=224, crop_size=224, rescale=True, rescale_factor=1/255.0, normalize=True,
                          image_mean=(0.48145466, 0.4578275, 0.40821073),
                          image_std=(0.26862954, 0.26130258, 0.27577711),
                          ):
    if images.dim() == 3:
        images = images.unsqueeze(0)
    B, H, W, C = images.shape
    images = images.float()
    scale = size / min(H, W)
    new_h, new_w = int(round(H * scale)), int(round(W * scale))
    images = images.permute(0,3,1,2)
    images = F.interpolate(images, size=(new_h, new_w), mode="bicubic", align_corners=False)
    h, w = images.shape[2:]
    top = (h - crop_size) // 2
    left = (w - crop_size) // 2
    images = images[:, :, top: top + crop_size, left: left + crop_size]
    if rescale:
        images = images * rescale_factor
    if normalize:
        mean = torch.tensor(image_mean, device=images.device).view(1,3,1,1)
        std = torch.tensor(image_std, device=images.device).view(1,3,1,1)
        images = (images - mean) / std
    return images

def resize_video_numpy(video: np.ndarray, resolution=(224, 224)):
    T, H, W, C = video.shape
    new_h, new_w = resolution
    resized = np.zeros((T, new_h, new_w, C), dtype=video.dtype)
    for i in range(T):
        resized[i] = cv2.resize(video[i], (new_w, new_h))
    return resized

def exponential_lr(step, base_lr=1e-3, gamma=0.99):
    return base_lr * (gamma ** step)
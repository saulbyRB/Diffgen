# diffgen/imputation/mask_utils.py
import torch

def random_box_mask(batch_size, image_shape, box_size):
    mask = torch.ones((batch_size, *image_shape))
    for i in range(batch_size):
        x = torch.randint(0, image_shape[1] - box_size, (1,))
        y = torch.randint(0, image_shape[2] - box_size, (1,))
        mask[i, :, x:x+box_size, y:y+box_size] = 0
    return mask

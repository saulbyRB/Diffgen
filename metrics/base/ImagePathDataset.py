# diffgen/metrics/base/ImagePathDataset.py

from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class ImagePathDataset(Dataset):
    """
    Dataset for loading images from file paths.
    """
    
    def __init__(self, image_paths, transform=None):
        """
        Initialize dataset with image paths and optional transforms.
        
        Args:
            image_paths (List[str | Path]): List of image paths
            transform (callable, optional): Transforms to apply to images
        """
        self.image_paths = [Path(p) for p in image_paths]
        self.transform = transform or T.ToTensor()
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image
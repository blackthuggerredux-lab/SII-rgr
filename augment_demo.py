import random
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

DATA_DIR = Path.home() / ".cache/kagglehub/competitions/ieee-ai-and-ml-demystified/train/train"
OUT_DIR = Path("results"); OUT_DIR.mkdir(exist_ok=True)

files = list(DATA_DIR.glob("cat.*.jpg"))
img = Image.open(random.choice(files)).convert("RGB")

flip = transforms.RandomHorizontalFlip(p=1.0)
jitter = transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
crop = transforms.RandomCrop(size=(int(img.height*0.7), int(img.width*0.7)))

aug_flip = flip(img)
aug_jitter = jitter(img)
aug_crop = crop(img)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, im, title in zip(axes,
                         [img, aug_flip, aug_jitter, aug_crop],
                         ["Оригинал", "HorizontalFlip", "ColorJitter", "RandomCrop"]):
    ax.imshow(im); ax.set_title(title, fontsize=14); ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "augmentation_demo.png", dpi=150)
print("Сохранено:", (OUT_DIR / "augmentation_demo.png").resolve())


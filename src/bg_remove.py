import sys
import io
from pathlib import Path
from PIL import Image
from rembg import remove
from tqdm import tqdm

BG_COLOR = (255, 255, 255)

def process_folder(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_images = sorted(src_dir.glob("*.jpeg")) + sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png"))
    dst_images = sorted(dst_dir.glob("*.png"))

    if len(dst_images) == len(src_images):
        print(f"  [skip] {dst_dir.name}: {len(dst_images)} preprocessed images already cached.")
        return

    print(f"  Processing {len(src_images)} images in {src_dir.name}/...")
    for src_path in tqdm(src_images, desc=f"  BG removal ({src_dir.name})"):
        dst_path = dst_dir / (src_path.stem + ".png")
        if dst_path.exists(): continue
        with open(src_path, "rb") as f:
            raw = f.read()
        removed = remove(raw)
        img = Image.open(io.BytesIO(removed)).convert("RGBA")
        bg = Image.new("RGBA", img.size, BG_COLOR + (255,))
        bg.paste(img, mask=img.split()[3])
        bg.convert("RGB").save(dst_path)

if __name__ == "__main__":
    base = Path(sys.argv[1])
    process_folder(base / "fashion-week-data" / "train", base / "preprocessed" / "train")
    process_folder(base / "fashion-week-data" / "test",  base / "preprocessed" / "test")
import os
from PIL import Image
from pathlib import Path

def resize_images(
    input_dir: str,
    output_dir: str,
    target_size: tuple[int, int] = (256, 256),
    extensions: tuple[str] = ('.png', '.jpg', '.jpeg')
):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for file in input_path.iterdir():
        if file.suffix.lower() in extensions:
            try:
                with Image.open(file) as img:
                    img = img.convert("RGB")  # Ensure RGB
                    img_resized = img.resize(target_size)
                    output_file = output_path / file.name
                    img_resized.save(output_file)
                    print(f"Saved: {output_file}")
            except Exception as e:
                print(f"Error processing {file.name}: {e}")

if __name__ == "__main__":
    resize_images(
        input_dir="/home/mattwood/Desktop/cifar10LLHF",
        output_dir="/home/mattwood/Desktop/cifar10LL",
        target_size=(32, 32)  # Change to your target resolution
    )

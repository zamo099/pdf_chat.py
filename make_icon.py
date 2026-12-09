from PIL import Image

image = Image.open("qwen.PNG").convert("RGBA")

image = image.resize((256, 256))

image.save(
    "qwen.ico",
    format="ICO",
    sizes=[
        (16, 16),
        (32, 32),
        (48, 48),
        (64, 64),
        (128, 128),
        (256, 256)
    ]
)

print("Qwen icon created successfully!")
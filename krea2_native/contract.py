from .checkpoints import *

KREA2_TEXT_LAYERS = (2,5,8,11,14,17,20,23,26,29,32,35)
KREA2_ALIGNMENT = 16

def validate_dimensions(width, height):
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("Krea 2 canvas dimensions must be positive")
    return ((width + 15)//16*16, (height + 15)//16*16)

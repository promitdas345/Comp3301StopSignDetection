import os
import cv2
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener


# FORMATS = [".bmp",".dib",".jpeg",".jpg",".jp2",".jpe",
# ".png",".pbm",".tif",".tiff",".webp",".hdr",".exr",".pic"]
MAXIMUM_SIZE = 1024
register_heif_opener()

#inp : str (image path)
#outp : numpy array (bgr colour space)
def heicToNumpy(path):
    
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)

#inp : str (image path)
#outp : numpy array (bgr colour space)
def load_image(path):
    file_extension = os.path.splitext(path)[1].lower()
    if file_extension in [".heic",".heif"]:
        image = heicToNumpy(path)
    else: 
        image = cv2.imread(path,cv2.IMREAD_UNCHANGED)
    return image

#inp: x y
#outp: int <- size factor
def calc_size_factor(height,width):
    return max(1.0, max(height, width) / MAXIMUM_SIZE)

#inp: np array
#outp: np array (resized)
def resize_image(image):
    height,width = image.shape[:2]
    size_factor = calc_size_factor(height, width)
    if size_factor == 1:
        return image
    new_height = max(1, round(height / size_factor))
    new_width = max(1, round(width / size_factor))
    return cv2.resize(image, (new_width,new_height), interpolation=cv2.INTER_AREA)

#inp: img path
#out: image
def save_image(image, outp=None, out_name=None,out_format="png",overwrite=False):

    if outp:
        target_dir = outp
    else: 
        target_dir = "."

    os.makedirs(target_dir, exist_ok=True)

    ext = out_format.lower().lstrip(".")
    if not ext:
        ext = "png"

    if out_name:
        base = os.path.splitext(out_name)[0]
    else:
        base = "output_image"

    path = os.path.join(target_dir,f"{base}.{ext}")

    counter = 0

    if not overwrite:
        while os.path.exists(path):
            path = os.path.join(target_dir,f"{base}_{counter}.{ext}")
            counter +=1

    result = cv2.imwrite(path,image)

    if not result:
        raise OSError(f"Failed to save image {path}")
    return path


#inp: image path
#outp: image
def single_convert(input_path, output_path, output_name,output_format="png"):
    if output_path:
        dir = output_path
    else:
        dir = "."
    if output_name:
        name = output_name
    else:
        name = os.path.splitext(os.path.basename(input_path))[0]
    if output_format:
        format = output_format
    else: 
        format = "png"
    image = load_image(input_path)
    resized = resize_image(image)
    return save_image(resized, dir, name,format)

#inp: bgr 
#outp: bgr clahe applied img
def apply_CLAHE(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    claheIMG = clahe.apply(l)
    claheMerge = cv2.merge((claheIMG, a,b))
    clahe = cv2.cvtColor(claheMerge, cv2.COLOR_LAB2BGR)
    return clahe


def rChannelBoost(image,factor=1.25):
    image = image.astype(np.float32)/255.0
    boost = image[:,:,2] * factor
    image[:,:,2] = np.clip(boost,0.0,1.0)
    return np.round(image * 255.0).astype(np.uint8) 


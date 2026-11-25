import os

import cv2 as cv
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener


class BatchConvert:
    
    def __init__(self, minimumSize: tuple[int, int] = (512, 512), outputImageName: str = None):
        register_heif_opener()
        # self.sizeFactor = sizeFactor
        self.minimumSize = minimumSize
        self._image_format = None
        self._image_name = outputImageName
        self._image = None
        self._path = None
        self._file = None
        self._supported_formats = [".bmp",".dib",".jpeg",".jpg",".jp2",".jpe",
                                ".png",".pbm",".pgm",".ppm",".pxm",".pnm",".tif",
                                ".tiff",".webp",".hdr",".exr",".pic",".avif",]
    def getSizeFactor(self):
        return self.sizeFactor
    
    def setSizeFactor(self, factor):
        self.sizeFactor = factor

    def getImageformat(self):
        return self._image_format

    def getImageName(self):
        return self._image_name

    def getImage(self):
        return self._image

    def getImageHeight(self):
        return self._image.shape[0]

    def getImageWidth(self):
        return self._image.shape[1]

    def getPath(self):
        return self._path

    def getFile(self):
        return self._file

    def getSupportedFormats(self):
        return self._supported_formats

    def getMinimumSize(self):
        return self.minimumSize
        
    def single_convert(self, input, output=None, format=None, output_name=None):
        self._file = input
        self._path = os.path.dirname(input)
        self._image_name = output_name or os.path.splitext(os.path.basename(input))[0]
        self._image_format = (format or os.path.splitext(input)[1]).lower().lstrip(".")

        if self._image_format in ("heic", "heif"):
            image = self.heicToNumPy(self._file)
        elif f".{self._image_format}" in self._supported_formats:
            image = self.toNumPy(self._file)
        else:
            image = self.toNumPy(self._file)

        self._image = self._resize(image)
        return self.save(output)

    def heicToNumPy(self, file):
        rgb_image = np.asarray(Image.open(file).convert("RGB"))
        return cv.cvtColor(rgb_image, cv.COLOR_RGB2BGR)

    def toNumPy(self, file):
        return cv.imread(str(file), cv.IMREAD_UNCHANGED)

    def minimumSizeCheck(self, pngimage):
        height, width = pngimage.shape[:2]
        return height >= self.minimumSize[0] and width >= self.minimumSize[1]

    def dynamicSizeFactor(self, image):
        height = image.shape[0]
        minSize = self.getMinimumSize()
        return height//minSize[0]

    def clahe(self,image):
        lab = cv.cvtColor(image,cv.COLOR_BGR2LAB)
        l,a,b = cv.split(lab)
        clahe = cv.createCLAHE(clipLimit=3, tileGridSize=(8,8))
        clahe_img = clahe.apply(l)
        merge = cv.merge((clahe_img,a,b))
        bgr = cv.cvtColor(merge, cv.COLOR_LAB2BGR)
        return bgr

                    
        
        

#tried using INTER_NEAREST, INTER_LINEAR,INTER_CUBIC, & INTER_LANCZ0S4 all of them are ass
    def _resize(self, image):
        height, width = image.shape[:2]
        sizeFactor = self.dynamicSizeFactor(image)
        new_size = (width // sizeFactor, height // sizeFactor)
        resized = cv.resize(image, new_size, interpolation=cv.INTER_AREAS)
        # if not self.minimumSizeCheck(resized):
        #     resized = cv.resize(
        #         resized,
        #         (self.minimumSize[1], self.minimumSize[0]),
        #         interpolation=cv.INTER_AREA,
        #     )
        return resized

    def save(self, output=None):
        output_path = output if output else self._path
        os.makedirs(output_path, exist_ok=True)
        image_name = self._image_name
        if not image_name.lower().endswith(".png"):
            image_name = f"{image_name}.png"
        image_path = os.path.join(output_path, image_name)
        counter = 0
        while os.path.exists(image_path):
            stem, extension = os.path.splitext(image_name)
            image_path = os.path.join(output_path, f"{stem}_{counter}{extension}")
            counter += 1
        cv.imwrite(image_path, self._image)
        return image_path

    def batch_convert(self, input_folder, output_folder, output_image_names=None):
        converted = []
        image_index = 0
        for image_name in os.listdir(input_folder):
            image_file = os.path.join(input_folder, image_name)
            if os.path.isfile(image_file):
                if isinstance(output_image_names, list):
                    output_name = output_image_names[image_index]
                else:
                    output_name = output_image_names
                converted.append(
                    self.single_convert(image_file, output_folder, output_name=output_name)
                )
                image_index += 1
        return converted

import glob
from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()

for path in glob.glob('images/Dataset/Multi Sign/*.HEIC'):
    Image.open(path).save(path[:-5] + '.jpg', quality=95)
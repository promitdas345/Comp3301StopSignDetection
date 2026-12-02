import os
from darkChannelPrior import dcp
from enhancement import apply_CLAHE, apply_Gamma, auto_gamma, denoise, sharpen
from utilities import load_image, resize_image, save_image


class PreprocessedImage:
    def __init__(self, source_path, output_path, image):
        self.source_path = source_path
        self.output_path = output_path
        self.image = image


def enhance_image(image, clahe= False, dcpB=False):

    enhanced = image
    enhanced = apply_Gamma(enhanced, auto_gamma(enhanced))
    enhanced = denoise(enhanced, method="bilateral")
    enhanced = sharpen(enhanced)
    
    if clahe != False:
        enhanced = apply_CLAHE(enhanced, clipLimit=2)
    if dcpB != False:
        enhanced, _, _ = dcp(enhanced)

    return enhanced

class PreprocessPipeline:
    def __init__(self,project_dir):
        self.project_dir = os.fspath(project_dir)

    def process(self, input_folder):
        preprocessed_dir = os.path.join(self.project_dir, "preprocessed")
        results = []
        for image_name in sorted(os.listdir(input_folder), key=str.lower):
            source_path = os.path.join(input_folder, image_name)
            if not os.path.isfile(source_path):
                continue

            image = resize_image(load_image(source_path))
            enhanced = enhance_image(image,clahe=False, dcpB=True)
            output_path = save_image(enhanced,outp=preprocessed_dir,
                out_name=os.path.splitext(image_name)[0] + "_preprocessed",
                out_format="png",
            )
            results.append(
                PreprocessedImage(
                    source_path=str(source_path),
                    output_path=output_path,
                    image=enhanced,
                )
            )
        return results

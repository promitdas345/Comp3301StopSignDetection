import os

from batch_convert import BatchConvert
from darkChannelPrior import dcp
from enhancement import apply_CLAHE, apply_Gamma, auto_gamma, denoise, grey_world, redBoost
from utilities import load_image, save_image


class PreprocessedImage:
    def __init__(self, source_path, output_path, image):
        self.source_path = source_path
        self.output_path = output_path
        self.image = image


def enhance_image(image):
    enhanced = grey_world(image)
    enhanced = denoise(enhanced, method="bilateral")
    enhanced, _, _ = dcp(enhanced)
    enhanced = apply_Gamma(enhanced, auto_gamma(enhanced))
    enhanced = apply_CLAHE(enhanced, clipLimit=1.5)
    return redBoost(enhanced)


class PreprocessPipeline:
    def __init__(
        self,
        project_dir,
    ):
        self.project_dir = os.fspath(project_dir)

    def process(self, input_folder):
        converted_dir = os.path.join(self.project_dir, "converted")
        preprocessed_dir = os.path.join(self.project_dir, "preprocessed")
        converted_paths = BatchConvert(
            input_folder=os.fspath(input_folder),
            output_folder=converted_dir,
            image_name="image",
            output_format="png",
        ).convert()

        results = []
        for source_path in converted_paths:
            image = load_image(source_path)
            enhanced = enhance_image(image)
            output_path = save_image(
                enhanced,
                outp=preprocessed_dir,
                out_name=os.path.splitext(os.path.basename(source_path))[0] + "_preprocessed",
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

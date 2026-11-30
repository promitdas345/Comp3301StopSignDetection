import os
from utilities import *

class BatchConvert:
    def __init__(self, input_folder, output_folder=None, image_name="output",output_format="png"):
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.image_name = image_name
        self.output_format = output_format

    def convert(self):
        converted = []
        count = 0
        for image in sorted(os.listdir(self.input_folder), key=str.lower):
            file_path = os.path.join(self.input_folder, image)
            if os.path.isfile(file_path):
                out_name = f"{self.image_name}_{count}"
                converted_image = single_convert(file_path,self.output_folder,out_name,self.output_format)
                converted.append(converted_image)
                count += 1

        return converted


if __name__ == "__main__":
    batch = BatchConvert(
        input_folder="Comp3301StopSignDetection/batch_convert_test_images/unconverted",
        output_folder="Comp3301StopSignDetection/batch_convert_test_images/converted",
        image_name="image_x",
        output_format="png",
    )

    print(batch.convert())


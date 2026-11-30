import os

from batch_convert import BatchConvert


def run():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_folder = os.path.join(project_dir, "images")
    output_folder = os.path.join(project_dir, "converted")
    converted_paths = BatchConvert(
        input_folder=input_folder,
        output_folder=output_folder,
        image_name="image_converted",
        output_format="png",
    ).convert()
    print(f"Converted {len(converted_paths)} images into {output_folder}")
    return converted_paths


if __name__ == "__main__":
    run()

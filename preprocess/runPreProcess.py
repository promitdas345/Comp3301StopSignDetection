import os

from preprocess import PreprocessPipeline


def run():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_folder = os.path.join(project_dir, "converted")
    results = PreprocessPipeline(project_dir).process(input_folder)
    print(f"Preprocessed {len(results)} images into {os.path.join(project_dir, 'preprocessed')}")
    return results


if __name__ == "__main__":
    run()

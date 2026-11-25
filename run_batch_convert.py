import os

from BatchConvert import BatchConvert


ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT_FOLDER = os.path.join(ROOT, "batch_convert_test_images", "unconverted")
OUTPUT_FOLDER = os.path.join(ROOT, "batch_convert_test_images", "converted")
OUTPUT_IMAGE_NAMES = "image.png"




def main():
    converter = BatchConvert(minimumSize=(512, 512))
    converted_files = converter.batch_convert(INPUT_FOLDER, OUTPUT_FOLDER,OUTPUT_IMAGE_NAMES)

    print("Converted files:")
    for file in converted_files:
        print(f"  {file}")

    # print("\nConverter state:")
    # print(f"  image format: {converter.getImageformat()}")
    # print(f"  image name: {converter.getImageName()}")
    # print(f"  image shape: {converter.getImage().shape}")
    # print(f"  input path: {converter.getPath()}")
    # print(f"  input file: {converter.getFile()}")
    # print(f"  size factor: {converter.getSizeFactor()}")
    # print(f"  minimum size: {converter.getMinimumSize()}")


if __name__ == "__main__":
    main()
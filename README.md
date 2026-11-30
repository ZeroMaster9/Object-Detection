# Object Detection and Background Removal with Mask R-CNN

Detects objects in pictures with a pretrained Mask R-CNN model, cuts each object out of its image and removes the background.

## Results

The `Screenshot *.png` files in this repository are example outputs from the notebook.

## Run it

The notebook is made for Google Colab.

1. Open [Google Colab](https://colab.research.google.com), choose File, then Upload notebook, and pick `Ahmed_Ramy_Maher.ipynb`.
2. Set the runtime to GPU.
3. Run the cells in order. The notebook installs Mask R-CNN (`mrcnn`) and loads the pretrained COCO weights.

## Built with

Python, TensorFlow, OpenCV, scikit-image, Matplotlib, Mask R-CNN (`mrcnn`) with COCO weights.

## License

Unlicense. See `LICENSE`.

# Object Detection and Background Removal with Mask R-CNN

Detects objects in pictures with a pretrained Mask R-CNN model, cuts each object out of its image and removes the background.

## Results

The `Screenshot *.png` files in this repository are example outputs from the notebook, from the author's own Colab run. They were not reproduced when this README was last updated (see "Tested").

## Run it

The notebook is made for Google Colab.

1. Open [Google Colab](https://colab.research.google.com), choose File, then Upload notebook, and pick `Ahmed_Ramy_Maher.ipynb`.
2. Set the runtime to GPU.
3. Run the cells in order. The notebook installs Mask R-CNN (`mrcnn`) and loads the pretrained COCO weights.

## Tested

An attempt to reproduce the notebook without Colab, on a 1-CPU machine with no GPU:

- With current TensorFlow (2.21, which uses Keras 3), the `Mask_RCNN-TF2` code cannot load the COCO weights (`load_weights` fails with a NotImplementedError about eager execution). The notebook needs an older TensorFlow 2.x with Keras 2, as on Colab when it was written.
- With TensorFlow 2.12 on CPU, the model built, the weights file downloaded (about 257 MB) and loaded, and detection ran on the sample image `images/2516944023_d00345997d_z.jpg`. The output was not correct: 100 detections, all class 79 with a score of 1.0. The cause was not found. The segmentation and background-removal cells were therefore not verified.
- `imgaug`, which `mrcnn`'s COCO sample imports, does not import on NumPy 2. It is only needed for training, and it was stubbed for this test.

So the notebook is not confirmed to work. If it fails for you on Colab, try a runtime with an older TensorFlow, and open an issue.

## Built with

Python, TensorFlow, OpenCV, scikit-image, Matplotlib, Mask R-CNN (`mrcnn`) with COCO weights.

## License

Unlicense. See `LICENSE`.

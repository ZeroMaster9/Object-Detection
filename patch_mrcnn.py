"""Patch Mask_RCNN-TF2 so it can load the COCO weights with TensorFlow 2.11 and 2.12.

The upstream load_weights() calls into tensorflow.python.keras, but the layers are built
with the standalone Keras package from TensorFlow 2.11 on. The call silently loads
nothing, so the model runs with random weights and returns 100 "detections" of class 79
with score 1.0. This replaces the by-name loading with a direct read of the HDF5 file.

Usage:  python patch_mrcnn.py Mask_RCNN-TF2
"""
import sys

path = sys.argv[1].rstrip("/") + "/mrcnn/model.py"
src = open(path).read()

if "Load each layer's weights by layer name" in src:
    print("already patched")
    sys.exit(0)

old_import = "        from tensorflow.python.keras.saving import hdf5_format\n"
start = src.index("            if by_name:\n                hdf5_format")
end = src.index("        # Update the log directory")
new = '''            layers = list(layers)
            if by_name:
                # Load each layer's weights by layer name straight from the HDF5 file.
                for layer in layers:
                    if layer.name not in f:
                        continue
                    group = f[layer.name]
                    names = [n.decode("utf8") if isinstance(n, bytes) else n
                             for n in group.attrs["weight_names"]]
                    values = [np.asarray(group[n]) for n in names]
                    if len(values) != len(layer.weights):
                        raise ValueError("Layer %s has %d weights but the file has %d" %
                                         (layer.name, len(layer.weights), len(values)))
                    layer.set_weights(values)
            else:
                keras_model.load_weights(filepath)

'''
src = src[:start] + new + src[end:]
src = src.replace(old_import, "")
open(path, "w").write(src)
print("patched", path)

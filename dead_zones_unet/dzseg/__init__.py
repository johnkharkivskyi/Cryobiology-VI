"""dzseg: semantic segmentation of necrotic ("Dead zone") holes in confocal slices of spheroids, annotation v2.

Modules: data (slices, annotation v2, folds), model (U-Net, torchvision encoders), train (one job), infer
(probability maps), metrics (fast instance matching without stardist), run (parallel jobs on all GPUs),
evaluate (cross-validation metrics with the team's dz_eval.py), dz_eval (verbatim copy of the team's module).
"""
__version__ = "0.1.0"

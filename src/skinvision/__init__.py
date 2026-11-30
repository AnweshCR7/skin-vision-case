"""Evaluation harness for the SkinVision assessment.

The demographic model is a lower bound. The photo model is a ResNet-18,
either ImageNet weights or a fine-tuned checkpoint, plus a logistic
regression. Both are described in ``model_design.md``.
"""

__version__ = "0.1.0"

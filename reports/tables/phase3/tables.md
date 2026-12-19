Best proposed aug seed by validation macro-F1: seed 1.

## Proposed model by data variant

Standard split, 2,911 test images. Mean ± sample std over the seeds.

| variant | seeds | accuracy | macro-F1 | weighted-F1 | macro AUC |
|---|---|---|---|---|---|
| raw | 3 | 0.9989 ± 0.0005 | 0.9982 ± 0.0003 | 0.9988 ± 0.0005 | 0.9982 ± 0.0002 |
| pre | 3 | 0.9982 ± 0.0005 | 0.9970 ± 0.0008 | 0.9982 ± 0.0005 | 0.9979 ± 0.0002 |
| aug | 3 | 0.9982 ± 0.0011 | 0.9977 ± 0.0006 | 0.9982 ± 0.0011 | 0.9978 ± 0.0000 |

## Comparison, full test set (aug)

Baselines and BioCLIP: 1 seed, no std; 95% CI from resampling near-copy groups. ms / image: model forward only, batch 1, GPU with AMP; image loading and preprocessing are not included.

| model | seeds | accuracy | macro-F1 | macro-F1 95% CI (1 seed) | groups in CI | macro AUC | parameters (M) | ms / image |
|---|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (aug) | 3 | 0.9982 ± 0.0011 | 0.9977 ± 0.0006 | - | - | 0.9978 ± 0.0000 | 31.0 | 5.0 |
| ResNet50 | 1 | 0.9973 | 0.9962 | 0.9870 to 0.9984 | 1364 | 0.9989 | 23.6 | 4.3 |
| DenseNet121 | 1 | 0.9990 | 0.9983 | 0.9894 to 1.0000 | 1364 | 0.9995 | 7.0 | 16.0 |
| EfficientNetV2-S | 1 | 0.9986 | 0.9980 | 0.9889 to 0.9998 | 1364 | 0.9996 | 20.2 | 15.3 |
| MobileNetV3-Large | 1 | 0.9983 | 0.9976 | 0.9880 to 0.9995 | 1364 | 0.9988 | 4.2 | 6.8 |
| ConvNeXt-T | 1 | 0.9986 | 0.9977 | 0.9880 to 0.9997 | 1364 | 0.9984 | 27.8 | 5.0 |
| ViT-B/16 | 1 | 0.9973 | 0.9968 | 0.9874 to 0.9989 | 1364 | 0.9997 | 85.8 | 5.8 |
| Swin-T | 1 | 0.9986 | 0.9976 | 0.9885 to 0.9998 | 1364 | 0.9991 | 27.5 | 8.2 |
| BioCLIP zero-shot | 1 | 0.4377 | 0.2847 | 0.2598 to 0.3012 | 1364 | 0.9074 | 86.2 | 6.0 |
| BioCLIP linear probe | 1 | 0.9962 | 0.9957 | 0.9872 to 0.9981 | 1364 | 0.9992 | 86.2 | 6.0 |

## Strict-clean test subsets

Macro averages run over the classes present in the subset. Several have very few images, so single errors move macro-F1 strongly.

| model | seeds | accuracy < 0.95 | macro-F1 < 0.95 | macro AUC < 0.95 | full test, same classes, macro-F1 (0.95) | images / classes < 0.95 | accuracy < 0.97 | macro-F1 < 0.97 | macro AUC < 0.97 | full test, same classes, macro-F1 (0.97) | images / classes < 0.97 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 0.9977 ± 0.0010 | 0.9977 ± 0.0009 | 0.9981 ± 0.0002 | 0.9979 ± 0.0004 | 1151 / 26 | 0.9986 ± 0.0006 | 0.9981 ± 0.0004 | 0.9982 ± 0.0002 | 0.9982 ± 0.0003 | 2383 / 30 |
| AyurLeaf-ProtoNet (pre) | 3 | 0.9957 ± 0.0015 | 0.9949 ± 0.0016 | 0.9977 ± 0.0003 | 0.9967 ± 0.0009 | 1151 / 26 | 0.9978 ± 0.0006 | 0.9965 ± 0.0012 | 0.9979 ± 0.0002 | 0.9970 ± 0.0008 | 2383 / 30 |
| AyurLeaf-ProtoNet (aug) | 3 | 0.9954 ± 0.0028 | 0.9966 ± 0.0015 | 0.9975 ± 0.0001 | 0.9974 ± 0.0008 | 1151 / 26 | 0.9978 ± 0.0013 | 0.9975 ± 0.0005 | 0.9978 ± 0.0000 | 0.9977 ± 0.0006 | 2383 / 30 |
| ResNet50 | 1 | 0.9939 | 0.9491 | 0.9987 | 0.9960 | 1151 / 26 | 0.9971 | 0.9956 | 0.9989 | 0.9962 | 2383 / 30 |
| DenseNet121 | 1 | 0.9974 | 0.9975 | 0.9992 | 0.9980 | 1151 / 26 | 0.9987 | 0.9982 | 0.9995 | 0.9983 | 2383 / 30 |
| EfficientNetV2-S | 1 | 0.9965 | 0.9917 | 0.9994 | 0.9976 | 1151 / 26 | 0.9983 | 0.9978 | 0.9996 | 0.9980 | 2383 / 30 |
| MobileNetV3-Large | 1 | 0.9957 | 0.9868 | 0.9986 | 0.9972 | 1151 / 26 | 0.9979 | 0.9972 | 0.9988 | 0.9976 | 2383 / 30 |
| ConvNeXt-T | 1 | 0.9965 | 0.9951 | 0.9982 | 0.9977 | 1151 / 26 | 0.9983 | 0.9972 | 0.9984 | 0.9977 | 2383 / 30 |
| ViT-B/16 | 1 | 0.9939 | 0.9814 | 0.9996 | 0.9963 | 1151 / 26 | 0.9966 | 0.9963 | 0.9997 | 0.9968 | 2383 / 30 |
| Swin-T | 1 | 0.9965 | 0.9592 | 0.9988 | 0.9976 | 1151 / 26 | 0.9983 | 0.9968 | 0.9991 | 0.9976 | 2383 / 30 |
| BioCLIP zero-shot | 1 | 0.4144 | 0.2961 | 0.8969 | 0.3327 | 1151 / 26 | 0.4612 | 0.2898 | 0.9050 | 0.2847 | 2383 / 30 |
| BioCLIP linear probe | 1 | 0.9904 | 0.9889 | 0.9989 | 0.9951 | 1151 / 26 | 0.9954 | 0.9954 | 0.9992 | 0.9957 | 2383 / 30 |

## Leak sensitivity

Images dropped from val/test as too close to a train image. Matched difference: dropped minus class-re-weighted test accuracy.

| model | seeds | dropped images | accuracy on dropped | clean test accuracy | matched difference |
|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 58 | 1.0000 ± 0.0000 | 0.9989 ± 0.0005 | 0.0002 ± 0.0003 |
| AyurLeaf-ProtoNet (pre) | 3 | 58 | 1.0000 ± 0.0000 | 0.9982 ± 0.0005 | 0.0013 ± 0.0018 |
| AyurLeaf-ProtoNet (aug) | 3 | 58 | 1.0000 ± 0.0000 | 0.9982 ± 0.0011 | 0.0007 ± 0.0006 |
| ResNet50 | 1 | 58 | 1.0000 | 0.9973 | 0.0049 |
| DenseNet121 | 1 | 58 | 1.0000 | 0.9990 | 0.0002 |
| EfficientNetV2-S | 1 | 58 | 1.0000 | 0.9986 | 0.0004 |
| MobileNetV3-Large | 1 | 58 | 1.0000 | 0.9983 | 0.0018 |
| ConvNeXt-T | 1 | 58 | 1.0000 | 0.9986 | 0.0004 |
| ViT-B/16 | 1 | 58 | 1.0000 | 0.9973 | 0.0006 |
| Swin-T | 1 | 58 | 1.0000 | 0.9986 | 0.0012 |
| BioCLIP zero-shot | 1 | 58 | 0.4138 | 0.4377 | -0.0031 |
| BioCLIP linear probe | 1 | 58 | 1.0000 | 0.9962 | 0.0008 |

## Open set, proposed model

Unknown set: one species (Gustavia) from one source. Threshold from validation images at 95% TPR.

| variant | seeds | score | AUROC | FPR at 95% TPR | unknown rejected |
|---|---|---|---|---|---|
| raw | 3 | max cosine (main score, fixed in advance) | 0.9416 ± 0.0673 | 0.2264 ± 0.2047 | 0.7736 ± 0.2047 |
| raw | 3 | max softmax (second result, added after seeing test results) | 0.9930 ± 0.0071 | 0.0249 ± 0.0368 | 0.9751 ± 0.0368 |
| raw | 3 | energy (secondary) | 0.9163 ± 0.0750 | 0.3831 ± 0.2639 | 0.6169 ± 0.2639 |
| pre | 3 | max cosine (main score, fixed in advance) | 0.9907 ± 0.0102 | 0.0191 ± 0.0146 | 0.9809 ± 0.0146 |
| pre | 3 | max softmax (second result, added after seeing test results) | 0.9981 ± 0.0015 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| pre | 3 | energy (secondary) | 0.9744 ± 0.0356 | 0.1824 ± 0.2798 | 0.8176 ± 0.2798 |
| aug | 3 | max cosine (main score, fixed in advance) | 0.8440 ± 0.1140 | 0.6128 ± 0.3261 | 0.3872 ± 0.3261 |
| aug | 3 | max softmax (second result, added after seeing test results) | 0.9875 ± 0.0085 | 0.0240 ± 0.0158 | 0.9760 ± 0.0158 |
| aug | 3 | energy (secondary) | 0.7596 ± 0.1801 | 0.7413 ± 0.3835 | 0.2587 ± 0.3835 |

## Open set, comparison (max softmax)

The proposed model is never compared by max cosine. BioCLIP was pretrained on organism images captioned with taxon names, which likely include these species: an outside reference, not an equal-footing baseline.

| model | seeds | score | AUROC | FPR at 95% TPR | unknown rejected |
|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (aug) | 3 | max softmax (second score, added after seeing its test results) | 0.9875 ± 0.0085 | 0.0240 ± 0.0158 | 0.9760 ± 0.0158 |
| ResNet50 | 1 | max softmax (its own score) | 0.9654 | 0.0871 | 0.9129 |
| DenseNet121 | 1 | max softmax (its own score) | 0.9029 | 0.2139 | 0.7861 |
| EfficientNetV2-S | 1 | max softmax (its own score) | 0.8898 | 0.2090 | 0.7910 |
| MobileNetV3-Large | 1 | max softmax (its own score) | 0.9973 | 0.0025 | 0.9975 |
| ConvNeXt-T | 1 | max softmax (its own score) | 0.8032 | 0.2114 | 0.7886 |
| ViT-B/16 | 1 | max softmax (its own score) | 0.9453 | 0.0945 | 0.9055 |
| Swin-T | 1 | max softmax (its own score) | 0.7197 | 0.4179 | 0.5821 |
| BioCLIP zero-shot | 1 | max softmax (its own score) | 0.6676 | 0.8806 | 0.1194 |
| BioCLIP linear probe | 1 | max softmax (its own score) | 0.9905 | 0.0348 | 0.9652 |

## McNemar, best proposed seed by validation

Proposed seed chosen by validation macro-F1. Holm over the comparisons of one test set. Images of one near-copy group are not independent, so p-values are likely too small.

| test set | images | proposed seed | compared with | errors (proposed) | errors (other) | only proposed right | only other right | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| full test | 2911 | 1 | ResNet50 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| full test | 2911 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| full test | 2911 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| full test | 2911 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| full test | 2911 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| full test | 2911 | 1 | ViT-B/16 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| full test | 2911 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| full test | 2911 | 1 | BioCLIP zero-shot | 4 | 1637 | 1633 | 0 | <1e-300 | <1e-300 |
| full test | 2911 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.312 |
| strict-clean 0.95 | 1151 | 1 | ResNet50 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.95 | 1151 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | ViT-B/16 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.95 | 1151 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | BioCLIP zero-shot | 4 | 674 | 670 | 0 | 2.72e-147 | 2.45e-146 |
| strict-clean 0.95 | 1151 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.312 |
| strict-clean 0.97 | 2383 | 1 | ResNet50 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.97 | 2383 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | ViT-B/16 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| strict-clean 0.97 | 2383 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | BioCLIP zero-shot | 4 | 1284 | 1280 | 0 | 6.82e-280 | 6.14e-279 |
| strict-clean 0.97 | 2383 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.312 |

## McNemar, all proposed seeds

Every proposed aug seed; Holm over all comparisons of one test set.

| test set | images | proposed seed | compared with | errors (proposed) | errors (other) | only proposed right | only other right | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| full test | 2911 | 1 | ResNet50 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| full test | 2911 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| full test | 2911 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| full test | 2911 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| full test | 2911 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| full test | 2911 | 1 | ViT-B/16 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| full test | 2911 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| full test | 2911 | 1 | BioCLIP zero-shot | 4 | 1637 | 1633 | 0 | <1e-300 | <1e-300 |
| full test | 2911 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.898 |
| full test | 2911 | 2 | ResNet50 | 3 | 8 | 6 | 1 | 0.125 | 1 |
| full test | 2911 | 2 | DenseNet121 | 3 | 3 | 1 | 1 | 1 | 1 |
| full test | 2911 | 2 | EfficientNetV2-S | 3 | 4 | 2 | 1 | 1 | 1 |
| full test | 2911 | 2 | MobileNetV3-Large | 3 | 5 | 3 | 1 | 0.625 | 1 |
| full test | 2911 | 2 | ConvNeXt-T | 3 | 4 | 2 | 1 | 1 | 1 |
| full test | 2911 | 2 | ViT-B/16 | 3 | 8 | 6 | 1 | 0.125 | 1 |
| full test | 2911 | 2 | Swin-T | 3 | 4 | 2 | 1 | 1 | 1 |
| full test | 2911 | 2 | BioCLIP zero-shot | 3 | 1637 | 1634 | 0 | <1e-300 | <1e-300 |
| full test | 2911 | 2 | BioCLIP linear probe | 3 | 11 | 9 | 1 | 0.0215 | 0.516 |
| full test | 2911 | 3 | ResNet50 | 9 | 8 | 6 | 7 | 1 | 1 |
| full test | 2911 | 3 | DenseNet121 | 9 | 3 | 1 | 7 | 0.0703 | 1 |
| full test | 2911 | 3 | EfficientNetV2-S | 9 | 4 | 2 | 7 | 0.18 | 1 |
| full test | 2911 | 3 | MobileNetV3-Large | 9 | 5 | 2 | 6 | 0.289 | 1 |
| full test | 2911 | 3 | ConvNeXt-T | 9 | 4 | 2 | 7 | 0.18 | 1 |
| full test | 2911 | 3 | ViT-B/16 | 9 | 8 | 6 | 7 | 1 | 1 |
| full test | 2911 | 3 | Swin-T | 9 | 4 | 1 | 6 | 0.125 | 1 |
| full test | 2911 | 3 | BioCLIP zero-shot | 9 | 1637 | 1629 | 1 | <1e-300 | <1e-300 |
| full test | 2911 | 3 | BioCLIP linear probe | 9 | 11 | 7 | 5 | 0.774 | 1 |
| strict-clean 0.95 | 1151 | 1 | ResNet50 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.95 | 1151 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | ViT-B/16 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.95 | 1151 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.95 | 1151 | 1 | BioCLIP zero-shot | 4 | 674 | 670 | 0 | 2.72e-147 | 7.07e-146 |
| strict-clean 0.95 | 1151 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.898 |
| strict-clean 0.95 | 1151 | 2 | ResNet50 | 3 | 7 | 5 | 1 | 0.219 | 1 |
| strict-clean 0.95 | 1151 | 2 | DenseNet121 | 3 | 3 | 1 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 2 | EfficientNetV2-S | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 2 | MobileNetV3-Large | 3 | 5 | 3 | 1 | 0.625 | 1 |
| strict-clean 0.95 | 1151 | 2 | ConvNeXt-T | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 2 | ViT-B/16 | 3 | 7 | 5 | 1 | 0.219 | 1 |
| strict-clean 0.95 | 1151 | 2 | Swin-T | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.95 | 1151 | 2 | BioCLIP zero-shot | 3 | 674 | 671 | 0 | 1.65e-147 | 4.45e-146 |
| strict-clean 0.95 | 1151 | 2 | BioCLIP linear probe | 3 | 11 | 9 | 1 | 0.0215 | 0.516 |
| strict-clean 0.95 | 1151 | 3 | ResNet50 | 9 | 7 | 5 | 7 | 0.774 | 1 |
| strict-clean 0.95 | 1151 | 3 | DenseNet121 | 9 | 3 | 1 | 7 | 0.0703 | 1 |
| strict-clean 0.95 | 1151 | 3 | EfficientNetV2-S | 9 | 4 | 2 | 7 | 0.18 | 1 |
| strict-clean 0.95 | 1151 | 3 | MobileNetV3-Large | 9 | 5 | 2 | 6 | 0.289 | 1 |
| strict-clean 0.95 | 1151 | 3 | ConvNeXt-T | 9 | 4 | 2 | 7 | 0.18 | 1 |
| strict-clean 0.95 | 1151 | 3 | ViT-B/16 | 9 | 7 | 5 | 7 | 0.774 | 1 |
| strict-clean 0.95 | 1151 | 3 | Swin-T | 9 | 4 | 1 | 6 | 0.125 | 1 |
| strict-clean 0.95 | 1151 | 3 | BioCLIP zero-shot | 9 | 674 | 666 | 1 | 8.99e-146 | 2.25e-144 |
| strict-clean 0.95 | 1151 | 3 | BioCLIP linear probe | 9 | 11 | 7 | 5 | 0.774 | 1 |
| strict-clean 0.97 | 2383 | 1 | ResNet50 | 4 | 7 | 5 | 2 | 0.453 | 1 |
| strict-clean 0.97 | 2383 | 1 | DenseNet121 | 4 | 3 | 1 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | EfficientNetV2-S | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | MobileNetV3-Large | 4 | 5 | 3 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | ConvNeXt-T | 4 | 4 | 1 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | ViT-B/16 | 4 | 8 | 6 | 2 | 0.289 | 1 |
| strict-clean 0.97 | 2383 | 1 | Swin-T | 4 | 4 | 2 | 2 | 1 | 1 |
| strict-clean 0.97 | 2383 | 1 | BioCLIP zero-shot | 4 | 1284 | 1280 | 0 | 6.82e-280 | 1.77e-278 |
| strict-clean 0.97 | 2383 | 1 | BioCLIP linear probe | 4 | 11 | 8 | 1 | 0.0391 | 0.898 |
| strict-clean 0.97 | 2383 | 2 | ResNet50 | 3 | 7 | 5 | 1 | 0.219 | 1 |
| strict-clean 0.97 | 2383 | 2 | DenseNet121 | 3 | 3 | 1 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 2 | EfficientNetV2-S | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 2 | MobileNetV3-Large | 3 | 5 | 3 | 1 | 0.625 | 1 |
| strict-clean 0.97 | 2383 | 2 | ConvNeXt-T | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 2 | ViT-B/16 | 3 | 8 | 6 | 1 | 0.125 | 1 |
| strict-clean 0.97 | 2383 | 2 | Swin-T | 3 | 4 | 2 | 1 | 1 | 1 |
| strict-clean 0.97 | 2383 | 2 | BioCLIP zero-shot | 3 | 1284 | 1281 | 0 | 4.14e-280 | 1.12e-278 |
| strict-clean 0.97 | 2383 | 2 | BioCLIP linear probe | 3 | 11 | 9 | 1 | 0.0215 | 0.516 |
| strict-clean 0.97 | 2383 | 3 | ResNet50 | 9 | 7 | 5 | 7 | 0.774 | 1 |
| strict-clean 0.97 | 2383 | 3 | DenseNet121 | 9 | 3 | 1 | 7 | 0.0703 | 1 |
| strict-clean 0.97 | 2383 | 3 | EfficientNetV2-S | 9 | 4 | 2 | 7 | 0.18 | 1 |
| strict-clean 0.97 | 2383 | 3 | MobileNetV3-Large | 9 | 5 | 2 | 6 | 0.289 | 1 |
| strict-clean 0.97 | 2383 | 3 | ConvNeXt-T | 9 | 4 | 2 | 7 | 0.18 | 1 |
| strict-clean 0.97 | 2383 | 3 | ViT-B/16 | 9 | 8 | 6 | 7 | 1 | 1 |
| strict-clean 0.97 | 2383 | 3 | Swin-T | 9 | 4 | 1 | 6 | 0.125 | 1 |
| strict-clean 0.97 | 2383 | 3 | BioCLIP zero-shot | 9 | 1284 | 1276 | 1 | 2.26e-278 | 5.65e-277 |
| strict-clean 0.97 | 2383 | 3 | BioCLIP linear probe | 9 | 11 | 7 | 5 | 0.774 | 1 |

## Background shortcut check, accuracy

Added after seeing test results; inference only. The first three columns keep the crop and enhancement of the pre images, which the pre and aug models were trained on; the last four use the whole photo, which the raw models were trained on. Compare columns within one geometry: across the two, leaf size and enhancement change as well. Grey is the preprocessing fill colour. The pre and aug models were trained with the background removed (all but a few images with a failed mask), so a visible background is unfamiliar input to them and this check cannot show a background shortcut learned by them. A greyed leaf still leaves its outline (not when the box is greyed), the box's size and place, cast shadows and the photo's shape, so accuracy above chance does not prove that the background is used, and accuracy below a reference does not rule out a weak cue. BioCLIP is not included: the probe's head was not saved, and the zero-shot model was not trained on this data. 2911 test images, 0 left out. Median share of the picture still visible: same crop, leaf greyed: 56%, photo, leaf greyed: 71%, photo, leaf box greyed: 53%.

| model | seeds | cut-out | cut-out, background put back | same crop, leaf greyed | original photo | photo, background greyed | photo, leaf greyed | photo, leaf box greyed |
|---|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 0.6380 ± 0.1170 | 0.8081 ± 0.0341 | 0.1816 ± 0.0378 | 0.9989 ± 0.0005 | 0.6710 ± 0.1295 | 0.4454 ± 0.0875 | 0.0799 ± 0.0175 |
| AyurLeaf-ProtoNet (pre) | 3 | 0.9982 ± 0.0005 | 0.9951 ± 0.0034 | 0.2778 ± 0.0016 | 0.9723 ± 0.0037 | 0.9749 ± 0.0053 | 0.2843 ± 0.0200 | 0.0466 ± 0.0181 |
| AyurLeaf-ProtoNet (aug) | 3 | 0.9982 ± 0.0011 | 0.9975 ± 0.0007 | 0.2365 ± 0.0275 | 0.9731 ± 0.0099 | 0.9785 ± 0.0120 | 0.2377 ± 0.0400 | 0.0270 ± 0.0022 |
| ResNet50 | 1 | 0.9973 | 0.9653 | 0.3411 | 0.8509 | 0.9430 | 0.3157 | 0.0158 |
| DenseNet121 | 1 | 0.9990 | 0.9966 | 0.2978 | 0.9468 | 0.9715 | 0.3260 | 0.0464 |
| EfficientNetV2-S | 1 | 0.9986 | 0.7279 | 0.0849 | 0.3672 | 0.9887 | 0.0773 | 0.0275 |
| MobileNetV3-Large | 1 | 0.9983 | 0.9213 | 0.1336 | 0.7183 | 0.9718 | 0.1408 | 0.0481 |
| ConvNeXt-T | 1 | 0.9986 | 0.9986 | 0.3418 | 0.9780 | 0.9715 | 0.3466 | 0.0265 |
| ViT-B/16 | 1 | 0.9973 | 0.9821 | 0.1852 | 0.8059 | 0.9519 | 0.1649 | 0.0268 |
| Swin-T | 1 | 0.9986 | 0.9973 | 0.3830 | 0.9777 | 0.9859 | 0.3250 | 0.0278 |
| no image: chance, all species | - | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 | 0.0333 |
| no image: chance within source | - | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 | 0.1127 |
| no image: majority class | - | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 | 0.1391 |
| no image: majority class per source | - | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 | 0.1663 |

## Background shortcut check, macro-F1

Macro average over the 30 species; same images and limits as the accuracy table above.

| model | seeds | cut-out | cut-out, background put back | same crop, leaf greyed | original photo | photo, background greyed | photo, leaf greyed | photo, leaf box greyed |
|---|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 0.6102 ± 0.0958 | 0.7851 ± 0.0143 | 0.1116 ± 0.0389 | 0.9982 ± 0.0003 | 0.6386 ± 0.1135 | 0.3314 ± 0.1124 | 0.0474 ± 0.0262 |
| AyurLeaf-ProtoNet (pre) | 3 | 0.9970 ± 0.0008 | 0.9940 ± 0.0037 | 0.1538 ± 0.0020 | 0.9434 ± 0.0151 | 0.9530 ± 0.0078 | 0.1521 ± 0.0157 | 0.0196 ± 0.0054 |
| AyurLeaf-ProtoNet (aug) | 3 | 0.9977 ± 0.0006 | 0.9970 ± 0.0006 | 0.1055 ± 0.0164 | 0.9564 ± 0.0119 | 0.9647 ± 0.0175 | 0.1073 ± 0.0229 | 0.0050 ± 0.0056 |
| ResNet50 | 1 | 0.9962 | 0.9650 | 0.1825 | 0.8458 | 0.9139 | 0.1924 | 0.0027 |
| DenseNet121 | 1 | 0.9983 | 0.9963 | 0.1630 | 0.9099 | 0.9484 | 0.1686 | 0.0175 |
| EfficientNetV2-S | 1 | 0.9980 | 0.7931 | 0.0224 | 0.4077 | 0.9768 | 0.0158 | 0.0034 |
| MobileNetV3-Large | 1 | 0.9976 | 0.9244 | 0.0728 | 0.7074 | 0.9524 | 0.0531 | 0.0127 |
| ConvNeXt-T | 1 | 0.9977 | 0.9979 | 0.1896 | 0.9613 | 0.9498 | 0.1988 | 0.0031 |
| ViT-B/16 | 1 | 0.9968 | 0.9784 | 0.1145 | 0.7770 | 0.9257 | 0.0848 | 0.0035 |
| Swin-T | 1 | 0.9976 | 0.9963 | 0.2612 | 0.9572 | 0.9675 | 0.2199 | 0.0066 |
| no image: chance, all species | - | - | - | - | - | - | - | - |
| no image: chance within source | - | - | - | - | - | - | - | - |
| no image: majority class | - | 0.0081 | 0.0081 | 0.0081 | 0.0081 | 0.0081 | 0.0081 | 0.0081 |
| no image: majority class per source | - | 0.0229 | 0.0229 | 0.0229 | 0.0229 | 0.0229 | 0.0229 | 0.0229 |

## Background shortcut check, accuracy per source dataset

A cue that only identifies the source dataset would show here as accuracy above 'chance within source'. Same limits as the accuracy table.

| model | version | BD7Species | BDMedicinalPlant | MedicinalLeafBD | Mymensingh |
|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | same crop, leaf greyed | 0.2061 ± 0.0400 | 0.2321 ± 0.0972 | 0.1083 ± 0.0328 | 0.1674 ± 0.1418 |
| AyurLeaf-ProtoNet (raw) | photo, leaf greyed | 0.5501 ± 0.1153 | 0.2972 ± 0.0710 | 0.3401 ± 0.0768 | 0.8426 ± 0.1045 |
| AyurLeaf-ProtoNet (raw) | photo, leaf box greyed | 0.0349 ± 0.0286 | 0.1021 ± 0.0911 | 0.0593 ± 0.0447 | 0.2861 ± 0.2506 |
| AyurLeaf-ProtoNet (pre) | same crop, leaf greyed | 0.4037 ± 0.0165 | 0.2687 ± 0.0701 | 0.1534 ± 0.0439 | 0.1845 ± 0.0928 |
| AyurLeaf-ProtoNet (pre) | photo, leaf greyed | 0.4213 ± 0.0331 | 0.2580 ± 0.0601 | 0.1392 ± 0.0343 | 0.2732 ± 0.0803 |
| AyurLeaf-ProtoNet (pre) | photo, leaf box greyed | 0.0132 ± 0.0229 | 0.0969 ± 0.0521 | 0.0186 ± 0.0162 | 0.1330 ± 0.0774 |
| AyurLeaf-ProtoNet (aug) | same crop, leaf greyed | 0.3666 ± 0.0222 | 0.2270 ± 0.0616 | 0.1210 ± 0.0191 | 0.0930 ± 0.0512 |
| AyurLeaf-ProtoNet (aug) | photo, leaf greyed | 0.3713 ± 0.0407 | 0.2300 ± 0.0644 | 0.1281 ± 0.0274 | 0.0515 ± 0.0446 |
| AyurLeaf-ProtoNet (aug) | photo, leaf box greyed | 0.0003 ± 0.0005 | 0.0986 ± 0.0030 | 0.0000 ± 0.0000 | 0.0086 ± 0.0149 |
| ResNet50 | same crop, leaf greyed | 0.3638 | 0.3346 | 0.3108 | 0.3691 |
| ResNet50 | photo, leaf greyed | 0.3148 | 0.2804 | 0.3001 | 0.4936 |
| ResNet50 | photo, leaf box greyed | 0.0057 | 0.0517 | 0.0000 | 0.0000 |
| DenseNet121 | same crop, leaf greyed | 0.3911 | 0.2494 | 0.2503 | 0.2060 |
| DenseNet121 | photo, leaf greyed | 0.4420 | 0.2481 | 0.2361 | 0.3820 |
| DenseNet121 | photo, leaf box greyed | 0.0038 | 0.0917 | 0.0000 | 0.2575 |
| EfficientNetV2-S | same crop, leaf greyed | 0.1225 | 0.1021 | 0.0368 | 0.0300 |
| EfficientNetV2-S | photo, leaf greyed | 0.1282 | 0.1111 | 0.0036 | 0.0000 |
| EfficientNetV2-S | photo, leaf box greyed | 0.0057 | 0.0956 | 0.0000 | 0.0000 |
| MobileNetV3-Large | same crop, leaf greyed | 0.1781 | 0.1240 | 0.1032 | 0.0730 |
| MobileNetV3-Large | photo, leaf greyed | 0.1857 | 0.1189 | 0.0427 | 0.3648 |
| MobileNetV3-Large | photo, leaf box greyed | 0.0009 | 0.0969 | 0.0000 | 0.2747 |
| ConvNeXt-T | same crop, leaf greyed | 0.4628 | 0.2519 | 0.3013 | 0.2361 |
| ConvNeXt-T | photo, leaf greyed | 0.4920 | 0.2545 | 0.3001 | 0.1588 |
| ConvNeXt-T | photo, leaf box greyed | 0.0000 | 0.0982 | 0.0012 | 0.0000 |
| ViT-B/16 | same crop, leaf greyed | 0.1960 | 0.1344 | 0.1839 | 0.3090 |
| ViT-B/16 | photo, leaf greyed | 0.2243 | 0.1331 | 0.1459 | 0.0687 |
| ViT-B/16 | photo, leaf box greyed | 0.0000 | 0.1008 | 0.0000 | 0.0000 |
| Swin-T | same crop, leaf greyed | 0.4647 | 0.4018 | 0.2562 | 0.4077 |
| Swin-T | photo, leaf greyed | 0.4326 | 0.3618 | 0.1779 | 0.2446 |
| Swin-T | photo, leaf box greyed | 0.0000 | 0.1047 | 0.0000 | 0.0000 |
| no image: chance, all species | - | 0.0333 | 0.0333 | 0.0333 | 0.0333 |
| no image: chance within source | - | 0.1429 | 0.1000 | 0.0714 | 0.1667 |
| no image: majority class | - | 0.2648 | 0.0853 | 0.0688 | 0.0000 |
| no image: majority class per source | - | 0.2648 | 0.0853 | 0.1329 | 0.1073 |

## Background shortcut check, images with visible background only

Only images where at least 20% of the picture is still visible after greying (threshold fixed before scoring). Species and sources differ from the full test set.

| model | seeds | same crop, leaf greyed (n = 2858), accuracy | same crop, leaf greyed (n = 2858), macro-F1 | photo, leaf greyed (n = 2858), accuracy | photo, leaf greyed (n = 2858), macro-F1 | photo, leaf box greyed (n = 2401), accuracy | photo, leaf box greyed (n = 2401), macro-F1 |
|---|---|---|---|---|---|---|---|
| AyurLeaf-ProtoNet (raw) | 3 | 0.1801 ± 0.0344 | 0.1115 ± 0.0375 | 0.4488 ± 0.0852 | 0.3323 ± 0.1117 | 0.0880 ± 0.0106 | 0.0513 ± 0.0262 |
| AyurLeaf-ProtoNet (pre) | 3 | 0.2764 ± 0.0018 | 0.1532 ± 0.0021 | 0.2831 ± 0.0203 | 0.1516 ± 0.0160 | 0.0496 ± 0.0123 | 0.0209 ± 0.0074 |
| AyurLeaf-ProtoNet (aug) | 3 | 0.2342 ± 0.0279 | 0.1047 ± 0.0162 | 0.2357 ± 0.0402 | 0.1067 ± 0.0228 | 0.0315 ± 0.0026 | 0.0054 ± 0.0059 |
| ResNet50 | 1 | 0.3404 | 0.1830 | 0.3156 | 0.1935 | 0.0179 | 0.0029 |
| DenseNet121 | 1 | 0.2960 | 0.1621 | 0.3247 | 0.1679 | 0.0550 | 0.0179 |
| EfficientNetV2-S | 1 | 0.0794 | 0.0212 | 0.0714 | 0.0145 | 0.0312 | 0.0036 |
| MobileNetV3-Large | 1 | 0.1295 | 0.0722 | 0.1368 | 0.0526 | 0.0571 | 0.0134 |
| ConvNeXt-T | 1 | 0.3422 | 0.1892 | 0.3467 | 0.1983 | 0.0304 | 0.0054 |
| ViT-B/16 | 1 | 0.1819 | 0.1143 | 0.1610 | 0.0840 | 0.0300 | 0.0020 |
| Swin-T | 1 | 0.3835 | 0.2637 | 0.3247 | 0.2221 | 0.0317 | 0.0131 |

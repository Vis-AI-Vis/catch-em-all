# layer-analysis Specification

## Purpose

Analyses one image across the model's 12 blocks/layers: where each block looks, how well each block's map agrees with occlusion, where background outlier tokens appear, and at which layer the image's nearest Pokémon becomes the final prediction.

## Requirements

### Requirement: Grad-CAM for every block
The system SHALL compute a Grad-CAM map for each of the 12 blocks for an image and a target class (default: top-1), using a single backward pass, with the same method and normalization as the existing Grad-CAM.

#### Scenario: Twelve maps
- **WHEN** per-block Grad-CAM is requested for an image
- **THEN** 12 maps (blocks 1–12) are returned, each at image size with values in [0, 1], plus the target class and its probability

#### Scenario: Consistent with single-block Grad-CAM
- **WHEN** the block-10 map of the per-block result is compared with the existing Grad-CAM for block 10
- **THEN** both maps are identical up to numerical precision

### Requirement: Agreement with occlusion per block
The system SHALL report, for an image and target, the agreement score between each block's Grad-CAM map and the occlusion map.

#### Scenario: Per-block agreement
- **WHEN** per-block agreement is requested
- **THEN** 12 agreement scores (one per block) are returned, computed with the existing agreement measure

#### Scenario: Gallery reference
- **WHEN** the gallery reference is computed
- **THEN** the median agreement per block over all gallery images is stored and can be loaded without recomputation

### Requirement: Outlier-token profile
The system SHALL report, per layer, how strongly the largest patch-token norm exceeds the typical (median) patch-token norm, and where in the image the strongest outlier tokens are.

#### Scenario: Profile
- **WHEN** the outlier profile of an image is requested
- **THEN** 12 values (max / median patch-token norm, layers 1–12) and the patch positions of the strongest tokens per layer are returned

### Requirement: Nearest Pokémon per layer
The system SHALL return, for each of the 12 layers, the most similar Pokémon dataset image with its label and similarity, and the first layer from which the nearest Pokémon equals the model's final prediction for all later layers.

#### Scenario: Stable layer found
- **WHEN** the nearest Pokémon of a bison photo predicted as Bouffalant is Bouffalant from layer 8 to 12
- **THEN** layer 8 is reported as the layer from which the answer is stable

#### Scenario: Never stable
- **WHEN** the nearest Pokémon at layer 12 differs from the final prediction
- **THEN** no stable layer is reported

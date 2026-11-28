# example-based-explanations Specification

## Purpose

Explains a prediction by example: which Pokémon images, and which regions of them, the model considers most similar to an input image or to an important region of it.

## Requirements

### Requirement: Nearest Pokémon neighbours
The system SHALL return the k Pokémon dataset images most similar to an input image in the model's internal image representation, each with its class and similarity score. The representation layer SHALL default to the final layer and be selectable.

#### Scenario: Neighbours of an animal photo
- **WHEN** the nearest neighbours of an animal image are requested with k = 5
- **THEN** 5 Pokémon images are returned, sorted by descending similarity, with class labels and scores

#### Scenario: Pokémon image as query
- **WHEN** a Pokémon dataset image is used as the query
- **THEN** the image itself is excluded from its neighbours

#### Scenario: Different layer
- **WHEN** neighbours are requested for an earlier layer
- **THEN** the neighbours are computed from that layer's representation and the layer is reported with the result

### Requirement: Cached Pokémon representations
Representations of the Pokémon dataset SHALL be computed once and stored on disk, keyed by model and layer, so repeated queries do not recompute them.

#### Scenario: Second query
- **WHEN** a neighbour query runs a second time for the same model and layer
- **THEN** the stored representations are loaded instead of being recomputed

#### Scenario: Different model
- **WHEN** representations are requested for a different model
- **THEN** they are computed and stored separately and never mixed with those of another model

### Requirement: "This looks like that" region matches
For a region of the input image, the system SHALL return the most similar regions in Pokémon images, each with the source image, region location and similarity. The region SHALL default to the most important region of the Grad-CAM map for the top-1 class.

#### Scenario: Default region
- **WHEN** region matches are requested without specifying a region
- **THEN** the region with the highest Grad-CAM value for the top-1 class is used and reported

#### Scenario: Match results
- **WHEN** region matches are computed with k = 5
- **THEN** 5 matches are returned, each identifying the Pokémon image, its class, the matched region's location and a similarity score, sorted by descending similarity

### Requirement: Combined explanation view
The system SHALL display, for a single image, the input, its top-k predictions with probabilities, the Grad-CAM and occlusion maps, the nearest Pokémon neighbours and the region matches with matched regions outlined.

#### Scenario: Gallery image
- **WHEN** the explanation view is requested for an image of the representative gallery
- **THEN** all parts are shown in one figure, together with the image's gallery category

#### Scenario: Arbitrary image
- **WHEN** the explanation view is requested for an image file outside the gallery
- **THEN** the same figure is produced without gallery metadata

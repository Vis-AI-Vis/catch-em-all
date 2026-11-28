# representative-gallery Specification

## Purpose

Provides a small, curated and reproducible set of example images (confident mistakes, style triplets, properly uncertain animals, Pokémon controls) on which all Phase II explanation methods are run and compared.

## Requirements

### Requirement: Candidate proposal per category
The system SHALL propose ranked candidate images for each gallery category (confident mistake, style triplet, properly uncertain, Pokémon control) from the saved Phase I predictions, without running the model. "Confident" SHALL mean confidence above a configurable threshold, default 0.5.

#### Scenario: Confident mistake candidates
- **WHEN** candidates are requested for the category "confident mistake" with the default threshold
- **THEN** only animal images with confidence > 0.5 are returned, grouped by (animal class, predicted Pokémon) pair and ranked by confidence

#### Scenario: Stricter threshold
- **WHEN** candidates are requested with threshold 0.7 (the Phase I threshold)
- **THEN** only images with confidence > 0.7 are returned

#### Scenario: Style triplet candidates
- **WHEN** candidates are requested for the category "style triplet"
- **THEN** each candidate consists of the original, background-removed and cartoonized version of the same AM-2k photo, with the Phase I prediction and confidence of all three
- **AND** photos whose prediction is confident in the background-removed version but not in the cartoonized version are ranked first

#### Scenario: Properly uncertain candidates
- **WHEN** candidates are requested for the category "properly uncertain"
- **THEN** animal images with the highest normalized entropy are returned

#### Scenario: Pokémon control candidates
- **WHEN** candidates are requested for the category "Pokémon control"
- **THEN** correctly classified Pokémon images are returned whose class is a predicted label of a confident mistake

### Requirement: Versioned manifest
The final selection SHALL be stored in a manifest file tracked by git. Each entry SHALL contain the repo-relative source path, the category, the true label, the Phase I predicted label, confidence and normalized entropy, a triplet group id (for style triplets) and a short reason for selection.

#### Scenario: Selection saved
- **WHEN** the user saves the curated selection
- **THEN** the manifest contains one entry per selected image with all fields above and no absolute paths

#### Scenario: Reproducible on another machine
- **WHEN** a teammate checks out the repository with the source datasets present under `images/`
- **THEN** the manifest alone is sufficient to rebuild the identical gallery

### Requirement: Gallery folder from manifest
The system SHALL copy the images listed in the manifest into `images/phaseII_representatives/<category>/`, keeping file names unique and traceable to their source.

#### Scenario: Build gallery
- **WHEN** the gallery is built from the manifest
- **THEN** every manifest entry has exactly one image file in `images/phaseII_representatives/`

#### Scenario: Missing source image
- **WHEN** a source image listed in the manifest does not exist locally
- **THEN** the build reports the missing path and still copies all other images

#### Scenario: Rebuild is idempotent
- **WHEN** the gallery is built a second time from an unchanged manifest
- **THEN** the folder content is unchanged and no duplicates are created

### Requirement: Load gallery with metadata
The gallery SHALL be loadable as a dataset that, for every image, exposes the model input together with its manifest entry (category, labels, Phase I prediction, triplet group).

#### Scenario: Iterate over gallery
- **WHEN** the gallery is loaded
- **THEN** each item provides the preprocessed image and its manifest metadata, in manifest order

#### Scenario: Filter by category
- **WHEN** only one category (e.g. "style triplet") is requested
- **THEN** only images of that category are returned, with triplet members grouped together

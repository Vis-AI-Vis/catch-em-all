# explanation-dashboard Specification

## Purpose

An interactive local dashboard in which a user uploads an image (or picks a gallery example) and explores why the Pokémon classifier predicts what it predicts: top guesses, where it looks, where hiding hurts, similar Pokémon images and matching regions.

## Requirements

### Requirement: Image input
The dashboard SHALL accept an uploaded image (JPG, PNG or WebP) or a selected example from the representative gallery as input, and explain exactly one input image at a time.

#### Scenario: Upload an image
- **WHEN** the user uploads a JPG, PNG or WebP image
- **THEN** the dashboard shows the image and its explanations

#### Scenario: Pick a gallery example
- **WHEN** the user selects a gallery example
- **THEN** the dashboard explains that image and shows its gallery category and the reason it was selected

#### Scenario: Unsupported file
- **WHEN** the user uploads a file that is not a readable image
- **THEN** the dashboard shows an error message and keeps running

### Requirement: Top guesses
The dashboard SHALL show the model's five most likely Pokémon with their probabilities and, next to the guess selector, an image of the selected Pokémon (initially the top guess) from the Pokémon dataset, so viewers can judge at a glance whether the guess makes sense.

#### Scenario: Show top guesses
- **WHEN** an image is explained
- **THEN** the five most likely Pokémon are listed in descending order of probability with percentages

#### Scenario: Image of the selected guess
- **WHEN** an image is explained
- **THEN** one image of the top-guessed Pokémon is shown next to the guess selector

#### Scenario: Another guess selected
- **WHEN** the viewer selects another of the five guesses
- **THEN** the image changes to that Pokémon

#### Scenario: Selected guess without dataset image
- **WHEN** the selected Pokémon has no image in the Pokémon dataset (e.g. Wyrdeer)
- **THEN** a "no image of this Pokémon in the dataset" note is shown instead of a picture

### Requirement: Saliency panels
The dashboard SHALL show a Grad-CAM overlay ("where it looks") and an occlusion overlay ("where hiding hurts") for the selected Pokémon, together with the agreement score between both maps.

#### Scenario: Default target
- **WHEN** an image is explained and no Pokémon is selected
- **THEN** both overlays explain the top guess

#### Scenario: Explain another guess
- **WHEN** the user selects another of the top five guesses
- **THEN** the Grad-CAM overlay, the occlusion overlay, the agreement score and the region matches are recomputed for that Pokémon

#### Scenario: Overlay opacity
- **WHEN** the user changes the overlay opacity
- **THEN** the overlays are redrawn with that opacity without recomputing the maps

### Requirement: Nearest Pokémon images
The dashboard SHALL show the five Pokémon dataset images most similar to the input, with names and similarity scores, for a user-selectable layer (1–12, default 12).

#### Scenario: Default layer
- **WHEN** an image is explained
- **THEN** the five most similar Pokémon images of layer 12 are shown with names and similarity scores

#### Scenario: Change layer
- **WHEN** the user selects another layer
- **THEN** the neighbours are recomputed for that layer and the layer is shown

### Requirement: Region matches
The dashboard SHALL show "this looks like that": the most important region of the input for the selected Pokémon and the most similar regions in Pokémon images, each outlined.

#### Scenario: Show region matches
- **WHEN** an image is explained
- **THEN** the input with its outlined region and five Pokémon images with their outlined matching regions are shown, with names and similarity scores

### Requirement: Plain-language explanations
Every panel SHALL include a short explanation written for viewers without a machine-learning background.

#### Scenario: Panel text
- **WHEN** a panel is displayed
- **THEN** it has a one- or two-sentence explanation of what it shows and how to read its colours or scores

### Requirement: Style triplet comparison
For gallery examples that belong to a style triplet, the dashboard SHALL offer a side-by-side comparison of the original, background-removed and cartoonized versions, showing for each version its top guess, Grad-CAM overlay and nearest Pokémon images.

#### Scenario: Compare a triplet
- **WHEN** the user selects a style-triplet example and opens the comparison
- **THEN** the three versions are shown side by side with prediction, Grad-CAM overlay and nearest Pokémon images

### Requirement: Precomputed Pokémon representations
The dashboard SHALL load the model and the Pokémon dataset representations once per server process and reuse them for all subsequent inputs; explaining a new image SHALL NOT reprocess the whole Pokémon dataset.

#### Scenario: Second upload
- **WHEN** a second image is explained in the same running dashboard
- **THEN** the model and the Pokémon representations are not loaded or computed again, and the explanation is shown within a few seconds on the development machine

#### Scenario: First start on a fresh machine
- **WHEN** the dashboard starts on a machine with only the repository checked out (no local datasets, predictions or caches)
- **THEN** it uses the committed Pokémon representations, downloads the Pokémon images and model weights once with a visible progress message, and does not recompute representations of the Pokémon dataset

### Requirement: Runs without local installation
The dashboard SHALL be deployable on Streamlit Community Cloud from the GitHub repository, so that viewers can use it in a web browser without installing anything.

#### Scenario: Open the deployed app
- **WHEN** a viewer opens the deployed dashboard's URL
- **THEN** the dashboard loads and can explain an uploaded image or a gallery example

#### Scenario: No artwork in the repository
- **WHEN** the repository content is inspected
- **THEN** it contains no Pokémon images; the dashboard obtains them from the original Kaggle dataset at runtime

### Requirement: Data sources and credits
The dashboard SHALL show the sources of the datasets and the model with credits, including that Pokémon are © Nintendo / Game Freak.

#### Scenario: Credits visible
- **WHEN** a viewer opens the "About / data sources" section
- **THEN** the Pokémon image dataset (Kaggle), the animal datasets, the model and the Pokémon copyright holders are named with links

### Requirement: Inside the model view
The dashboard SHALL offer an "Inside the model" view for the current image that shows a plain-language model diagram, Grad-CAM for all 12 blocks for the selected Pokémon, agreement with occlusion per block (current image and gallery median), the outlier-token profile, and the nearest Pokémon per layer with the layer from which the answer is stable.

#### Scenario: Open the view
- **WHEN** the viewer opens the "Inside the model" view for an image
- **THEN** all five parts are shown for that image and the currently selected Pokémon

#### Scenario: Honest note on block choice
- **WHEN** the per-block agreement is displayed
- **THEN** a note states that blocks 3–11 agree similarly with occlusion (block 8 slightly highest, block 10 close behind), that the last block is clearly worse, why block 10 is used by default, and that agreement does not prove where the model decides

#### Scenario: Selected Pokémon changes
- **WHEN** the viewer selects another of the top five guesses
- **THEN** the per-block Grad-CAM maps and agreement scores are shown for that Pokémon

### Requirement: Selectable Grad-CAM block
The "where it looks" panel SHALL let the viewer choose the block (1–12) used for the Grad-CAM map, with block 10 as the default; the agreement score SHALL refer to the chosen block.

#### Scenario: Default block
- **WHEN** an image is explained without changing the block
- **THEN** the Grad-CAM map and agreement score are those of block 10

#### Scenario: Other block
- **WHEN** the viewer selects block 8
- **THEN** the Grad-CAM map and the agreement score are recomputed for block 8, and the occlusion map is not recomputed

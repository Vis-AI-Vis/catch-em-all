# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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

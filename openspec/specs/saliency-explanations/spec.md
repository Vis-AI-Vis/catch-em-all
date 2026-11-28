# saliency-explanations Specification

## Purpose

Shows which regions of an input image drive the Pokémon classifier towards a given class, so users can see where the model "looks" when it (mis)identifies a real animal as a Pokémon.

## Requirements

### Requirement: Class-specific Grad-CAM map
The system SHALL compute a Grad-CAM heatmap for an image and a target class, at the input image's resolution, with values normalized to [0, 1]. The target class SHALL default to the top-1 prediction and accept any class.

#### Scenario: Default target
- **WHEN** a Grad-CAM map is requested for an image without a target class
- **THEN** the map explains the top-1 predicted class and reports that class and its probability

#### Scenario: Alternative target
- **WHEN** a Grad-CAM map is requested for the same image with the 2nd-ranked class as target
- **THEN** a map for that class is returned, which can differ from the top-1 map

#### Scenario: Output shape
- **WHEN** a map is computed for any image
- **THEN** it has the same height and width as the displayed image and all values lie in [0, 1]

### Requirement: Patch occlusion map
The system SHALL compute an occlusion map for an image and a target class by hiding image regions one at a time and recording the drop in the target class score. Region size, stride, fill value and score (log-probability by default, or probability) SHALL be configurable.

#### Scenario: Score drop
- **WHEN** an occlusion map is computed with the default score
- **THEN** each region's value is the target log-probability on the full image minus the log-probability with that region hidden, and the map reports the unoccluded probability

#### Scenario: Probability score
- **WHEN** an occlusion map is computed with the probability score
- **THEN** each region's value is the drop in the target probability

#### Scenario: Region size, stride and fill
- **WHEN** the region size, stride or fill value is changed
- **THEN** the map is recomputed with those settings and the settings are reported with the result

### Requirement: Agreement between saliency methods
The system SHALL report a numeric agreement score between the Grad-CAM and occlusion maps of the same image and class.

#### Scenario: Compare maps
- **WHEN** both maps exist for an image and class
- **THEN** a rank correlation between the two maps is reported

### Requirement: Saliency visualisation
The system SHALL display a saliency map as a semi-transparent overlay on the input image, with a legend explaining the colour scale in non-technical terms.

#### Scenario: Overlay
- **WHEN** a saliency map is displayed
- **THEN** the original image remains recognisable under the overlay, and the title names the method, the target class and its probability

#### Scenario: Style triplet comparison
- **WHEN** the maps of a style triplet are displayed
- **THEN** the original, background-removed and cartoonized versions are shown side by side with the same colour scale

# AI Interaction Record — Phase II: Global Dashboard

**Project:** Catch 'em all — Pokémon classifier and real-animal OOD predictions  
**AI tool:** ChatGPT  
**Period:** 3–7 December 2026  
**Scope:** My contribution to the AI-assisted pair: Global Visual Evidence and Exceptional Confidence.

This is a selective, condensed record of the development conversation. Prompts are translated or paraphrased from Chinese, and AI responses are summarized rather than quoted verbatim. Repeated requests, routine setup and unrelated discussions are omitted.

## 1. Moving from local to global analysis

**My prompt:** The existing dashboard already covers individual-image explanations. Can we analyze many real animals and Pokémon to understand what visual features the model generally uses?

**AI response:** Suggested neuron-level exploration and dataset-level attribution aggregation. It helped identify patch-level attribution as a way to connect internal model information with image regions.

**My decision:** I wanted an extension of the existing local Grad-CAM, occlusion and similarity analysis, not another complex neuron-level tool. I therefore focused on patterns across multiple animal–Pokémon pairs.

**Outcome:** A new global research direction was established: investigating shared visual evidence in confidently misclassified animals and the corresponding Pokémon.

## 2. Refining the visualization design

**My prompt:** The neuron-level analysis is too complicated, and averaged heatmaps are not intuitive. Show the animal and the corresponding Pokémon side by side, mark their most important patches, and let me change the transformer block.

**AI response:** Implemented a paired-image gallery with numbered red boxes indicating the highest-ranked positive patch attributions. It added a shared block selector and a control for the number of marked patches, keeping the image pairs fixed when switching blocks.

**My decision:** I rejected the earlier neuron-level and averaged-heatmap designs. A direct image comparison makes it easier to recognize features such as ears, horns and facial structures. Averaging unaligned images can hide the relevant structures.

**Outcome:** Global Visual Evidence supports comparisons across all 12 ViT blocks. It uses positive token-wise gradient × activation scores for the final target logit; confidence refers to the final prediction, not a separate prediction at each block.

## 3. Interpreting actual visualization results

**My prompt:** These are the screenshots for blocks 6 and 10. What can we conclude?

**AI response:** Suggested that some displayed examples showed a shift toward more distinctive local regions in block 10, including ears, horns and facial regions. The examples included antelope–Sawsbuck, cattle–Bouffalant and cat–Mightyena pairs.

**My decision / outcome:** Used the screenshots as a starting point for investigating cross-layer differences, rather than treating the AI's interpretation as an established result.

**Limitation:** These are preliminary qualitative observations. The same number of marked patches is displayed for each image, so their locations alone cannot establish that attribution becomes more concentrated or that a highlighted feature causes the prediction.

## 4. Introducing exceptional confidence within an animal species

**My prompt:** Do not remove the background again. The images are already classified in this folder. Find unusual cases where most animals of one species have low confidence for a particular Pokémon, but one or a few images have very high confidence for it. Compare the animal with that Pokémon, add the feature to the Global page, and remove the previous low-confidence section.

**AI response:** Revised the data loader to use `assets/animal/fg_classified/<species>/` directly. Proposed retaining the high-confidence gallery and replacing the separate low-confidence gallery with an Outlier Explorer.

**My decision:** I specified the species-based research question and the dataset source. I removed the standalone low-confidence gallery because it did not provide sufficiently useful comparisons for my investigation.

**Outcome:** The Global page now addresses two related questions: which visual evidence is shared by high-confidence animal–Pokémon pairs, and why individual animals receive exceptional confidence compared with their own species.

## 5. Correcting the AI's outlier implementation

**My prompt:** The previous code does not really follow my requirement. I want to compare confidence for the same Pokémon across all animals of a species, not simply find rare predicted labels.

**AI response:** Identified a mismatch in its first implementation: rare Top-1 predictions are not equivalent to unusual probabilities for a fixed target class. Revised the code to store the full 1,025-class probability vector and examine the target probability across the entire species. It added a typical same-species image near the median target probability, alongside the exceptional animal and a correctly classified Pokémon reference. All three are explained for the same target class.

The AI also added a patch-masking test comparing the target probability after hiding the marked patches with the mean probability after hiding the same number of randomly selected unmarked patches (five trials).

**My decision:** Insisted on the actual within-species probability comparison. Accepted the typical-animal control because it directly addresses the question, unlike a separate low-confidence gallery.

**Outcome:** Revised code package `Phase2_Global_Outlier_v2.zip`. Both sections support block-wise exploration. Code was provided and the AI reported simulated tests, but real-data attribution and masking results still need to be evaluated on the local machine.

## 6. Encountering a failed threshold-based search

**My prompt / observed result:** The dashboard showed “0 eligible exceptional images.” What do the outlier criteria mean?

**AI response:** Explained the default filters: at least ten animals per species; target confidence at least 90%; at most three exceptional images and at most 10% of the species; the 90th percentile of the remaining target probabilities at most 30%. Correctly classified Pokémon references require at least 80% confidence. Suggested relaxing the adjustable thresholds to 80%, five images and P90 of 50%.

**My decision / outcome:** Inspected the adjustable criteria. The dashboard showed a completed scan of 1,800 animals and 2,503 Pokémon. Whether the relaxed settings yielded cases is not established by this conversation.

**Further suggestion:** The AI proposed replacing strict filtering with a ranking based on confidence, the difference from ordinary same-species probabilities and rarity. This alternative ranking was discussed but is not confirmed as implemented. The zero-result case demonstrates why AI-generated thresholds must be checked on real data.

## 7. Rejecting an unnecessary additional feature

**My prompt:** Would it be meaningful to put a Pokémon and a real animal together in one image and feed it into the classifier?

**AI response:** Suggested an experiment on competing visual evidence, with controls for object size and position.

**My decision:** I decided not to pursue it. The model was designed for single-label Pokémon classification, and combining two objects would introduce scale, position and composition changes that complicate the interpretation.

**Outcome:** Kept the two global features rather than adding an experiment with a less direct connection to our research question.

## Implementation status

On 7 December, I pushed the four dashboard-related Python files to `tianxiang/global-analysis` in the shared repository (`1881d23`). The large local animal dataset and caches were not uploaded. The dataset must therefore be made available separately for reproduction. This record covers my Phase II contribution, not the complete AI interactions of the other pair or Phase I.

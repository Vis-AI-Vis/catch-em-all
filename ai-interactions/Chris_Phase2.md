# Summary of our AI-assisted Phase II work

**Phase II AI team: Christopher Fichtel and Tianxiang Guo**

We used generative AI mainly to turn our own research ideas into working code, explore alternative visualisation designs and test whether the resulting explanations were technically and visually convincing. Our research questions were motivated by Phase I observations of confident out-of-distribution (OOD) predictions and by explanation methods discussed in the lectures. In particular, we wanted to understand which visual regions support a prediction, how representations and visual evidence change across transformer blocks, and why some individual animals receive exceptionally high confidence for a particular Pokémon.

## How AI influenced our decisions

### Local explanations and internal representations

Christopher's work focused on individual-image explanations and model representations. AI helped create the representative gallery, Grad-CAM and occlusion analyses, embedding cache, nearest-neighbour retrieval, patch-region matching and interactive Streamlit dashboard. Typical prompts requested an OpenSpec plan, reusable implementation modules, an upload-and-explore dashboard and comparisons across all transformer blocks.

We accepted the structure of “where does it look?”, “what does it see?” and “how does the answer develop across layers?”. Token-wise Grad-CAM weighting, mean-colour occlusion, caching and moving sliders next to their visualisations were retained after testing. Block 10 was used as a practical default for region matching, not as a universally optimal layer.

Other suggestions required correction. The initial probability-drop and white-fill occlusion design produced nearly flat maps for highly confident predictions; we switched to log-probability drop and mean-colour filling. A comparison across 12 blocks showed that neighbouring blocks had similar agreement with occlusion, so we rejected the claim that block 10 was the best block. Early-layer nearest-neighbour results were also difficult to interpret because many Pokémon had very similar representations at these layers.

### From local explanations to global visual evidence

Tianxiang extended the existing dashboard to explore recurring visual evidence across images rather than adding more individual-image explanations. AI initially suggested neuron-level exploration and averaged attribution heatmaps. We rejected these designs because they were too detailed for the research question or difficult to interpret across images with different poses and shapes.

Through iterative feedback, we developed **Global Visual Evidence**, which compares high-confidence animal images with reference Pokémon for their predicted classes. Numbered red boxes highlight the highest-ranked positive token-wise gradient × activation contributions to the target logit. The same image pairs can be inspected across the 12 transformer blocks, with an adjustable number of marked patches. The data loader was changed to read the existing species-labelled foreground images directly, without repeating background removal. A separate low-confidence gallery was removed because it did not provide a sufficiently useful comparison for this question.

### Exceptional confidence within a species

Tianxiang proposed a second global investigation: find cases where most animals of a species have low predicted probability for a particular Pokémon, but a small number have exceptionally high probability for that same class.

The first AI-generated implementation counted rare Top-1 labels, which did not answer this question. After human correction, the implementation was revised to use full class probability vectors and compare the same target Pokémon probability across the species. The resulting **Exceptional Confidence** view compares an exceptional animal, a correctly classified reference Pokémon and a typical animal of the same species selected near the median target probability. All three are explained with respect to the same target class, and the block selector supports layer-wise comparison. AI also helped implement a marked-patch masking test with random-patch controls as an optional sensitivity check.

The initial screening thresholds returned zero eligible cases despite the dataset scan being complete. We examined the filtering criteria and discussed relaxing them. A later dashboard run displayed three eligible exceptional images. For example, one of 90 rabbits received 84.3% probability for Piloswine, whereas the median target probability among the remaining rabbits was 0.04%. One of 90 dogs received 82.9% probability for Mightyena, compared with a remaining-sample median of 0.78%. These are dataset-relative candidates for further explanation, not evidence that any particular visual feature caused the predictions. A ranking-based alternative was discussed but was not confirmed as implemented.

We also considered combining an animal and a Pokémon into a single input. We decided not to pursue this experiment because the model is a single-label classifier and a composite input would introduce additional changes in scale, position and composition, making interpretation less direct.

### Presentation and communication

AI helped draft the presentation structure, shorten Phase I and organise Phase II around research questions followed by interactive dashboard demonstrations. We used these drafts as starting points, selected relevant figures, corrected unsupported interpretations and removed redundant material. We preferred a question-driven narrative over a catalogue of dashboard functions.

## Representative prompts and feedback

The following examples combine prompts from both members. Some are condensed or translated rather than verbatim quotations.

- Open the black box with Grad-CAM and occlusion, and build an interactive dashboard for uploaded images.
- Compare all transformer blocks and explain why block 10 is used.
- The maps are flat; the sliders belong next to their corresponding visualisations; the early-layer result is misleading.
- Extend the local analysis to multiple animal–Pokémon pairs. Show important patches side by side and let us change the transformer block.
- Use the existing classified foreground images. Do not remove the background again.
- Find animals with exceptionally high confidence for a fixed Pokémon compared with other animals of the same species, rather than simply finding rare Top-1 predictions.
- Compare blocks 6 and 10 and identify possible recurring visual structures without overstating the evidence.
- Shorten the presentation and organise the dashboard demonstrations around the research questions.

## Failures and limitations

AI sometimes produced plausible-looking code or interpretations that were not sufficiently supported. Local-analysis implementation problems included an incorrect forward hook that disturbed the model output, incorrect image-grid assumptions, notebook conflicts with an open VS Code copy, flat occlusion maps and background-dominated region matches. In the global analysis, the initial neuron-level and averaged-heatmap designs did not fit the visual task, while the initial outlier definition and overly restrictive thresholds failed to address or reveal the intended cases.

AI also occasionally treated a particular layer or visual feature as decisive based on limited evidence. We therefore distinguished visual observations from hypotheses. Highlighted regions are attribution estimates, not literal attention or causal proof. A fixed number of marked patches does not establish that attribution becomes more concentrated in later layers. Masking changes the input and should be interpreted as a sensitivity check, not definitive causal evidence. Reference selection, the displayed examples and the outlier thresholds can also influence the patterns observed.

Human intervention was particularly important when defining the texture-versus-shape hypothesis, selecting examples, rejecting unhelpful visualisations, correcting the fixed-target outlier definition, interpreting results and choosing presentation priorities. We remained responsible for methodology and interpretation; AI was a tool for implementation and exploration, not an independent authority on our findings.

## Emerging best practices

- Start with human-defined research questions and hypotheses rather than asking AI to generate more features.
- Specify data sources, comparison groups, target classes and intended interactions before implementation.
- Use AI to implement and compare alternatives, but test generated code on actual data and inspect the visual outputs.
- Give short, specific feedback and request corrections instead of accepting the first implementation.
- Verify numerical and visual claims, distinguish observations from hypotheses and avoid unsupported causal interpretations.
- Keep a chronological record of prompts, decisions and failures.
- Remove redundant visualisations and stop adding features when the research questions are adequately addressed.
- Manually review AI-generated documentation and presentation text.

Overall, AI was most useful for rapid implementation, debugging support and iterative visualisation design. It enabled us to extend individual-image analysis into an interactive, cross-layer and within-species investigation. It was less reliable for methodological judgement, interpretation and deciding which results deserved presentation time. Human feedback and verification were essential throughout.

## Detailed records and scope

- Christopher's detailed chronology and additional examples: `docs/ai-interaction-log.md` (as referenced in the original team summary).
- Tianxiang's condensed interaction record: `ai-interactions/phase2-global-dashboard.md` (to be included in the repository).

This summary combines the AI-assisted pair's Phase II experiences. The final GenAI reflection should additionally integrate the Phase I reflection and a comparison with the human-only pair based on their actual research methods and findings. This document does not claim that one pair performed better than the other.


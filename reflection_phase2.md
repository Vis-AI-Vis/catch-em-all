# Final Reflection on Generative AI Usage

**Project:** Catch 'em All — When a Pokémon Classifier Sees the Real World  
**Team:** Vis-AI-Vis  
**Members:** Thomas Hartmann, Muhid Syed Muhammad, Christopher Fichtel, Tianxiang Guo

## Context and role switching

Our project investigates confident out-of-distribution predictions of a Pokémon classifier. The purpose of the AI4Vis track was to understand how generative AI changes the visualization and analytical process, rather than to determine which pair performs better.

| Phase | AI-assisted pair | Human-only pair |
| --- | --- | --- |
| I — Model behavior | Thomas Hartmann, Muhid Syed Muhammad | Christopher Fichtel, Tianxiang Guo |
| II — What the model learned | Christopher Fichtel, Tianxiang Guo | Thomas Hartmann, Muhid Syed Muhammad |

Both pairs investigated the same model and shared research questions, while developing their own approaches. Switching roles allowed us to experience both AI-assisted and human-led analysis.

## Phase I: How AI influenced exploration

In Phase I, the AI-assisted pair used generative AI to support inference code, confidence and entropy analysis, visualization, feature extraction and input perturbation scripts. This made it possible to explore different visual attributes, including CLIP-derived descriptors, saturation and texture, and to compare original, foreground and silhouette images. The bubble matrix exposed recurring animal-to-Pokémon mappings, while feature comparisons suggested associations between high confidence and visual characteristics such as horns, stripes and spots.

The human-only pair approached the problem through confidence and entropy distributions, animal-class comparisons, representative images and input modifications. Direct inspection of high-confidence cases led to the hypothesis that horn and head structures could be relevant visual cues. Both approaches identified recurring confident predictions, including cattle classified as Bouffalant. Their contributions were complementary: the human-only analysis provided visually grounded hypotheses, while the AI-assisted analysis broadened the range of attributes and transformations investigated.

The feature comparisons did not establish causality. In particular, a difference between high- and low-confidence groups does not establish a strong relationship across all samples. AI-generated interpretations therefore needed to be checked against the actual figures and the scope of the experiment.

## Phase II: AI-assisted investigation

**AI-assisted pair:** Christopher Fichtel and Tianxiang Guo.

We used generative AI mainly to turn our own research ideas into working code, explore alternative visualisation designs and test whether the resulting explanations were technically and visually convincing. Our research questions were motivated by Phase I observations of confident out-of-distribution (OOD) predictions and by explanation methods discussed in the lectures. In particular, we wanted to understand which visual regions support a prediction, how representations and visual evidence change across transformer blocks, and why some individual animals receive exceptionally high confidence for a particular Pokémon.

### How AI influenced our decisions

#### Local explanations and internal representations

Christopher's work focused on individual-image explanations and model representations. AI helped create the representative gallery, Grad-CAM and occlusion analyses, embedding cache, nearest-neighbour retrieval, patch-region matching and interactive Streamlit dashboard. Typical prompts requested an OpenSpec plan, reusable implementation modules, an upload-and-explore dashboard and comparisons across all transformer blocks.

We accepted the structure of “where does it look?”, “what does it see?” and “how does the answer develop across layers?”. Token-wise Grad-CAM weighting, mean-colour occlusion, caching and moving sliders next to their visualisations were retained after testing. Block 10 was used as a practical default for region matching, not as a universally optimal layer.

Other suggestions required correction. The initial probability-drop and white-fill occlusion design produced nearly flat maps for highly confident predictions; we switched to log-probability drop and mean-colour filling. A comparison across 12 blocks showed that neighbouring blocks had similar agreement with occlusion, so we rejected the claim that block 10 was the best block. Early-layer nearest-neighbour results were also difficult to interpret because many Pokémon had very similar representations at these layers.

#### From local explanations to global visual evidence

Tianxiang extended the existing dashboard to explore recurring visual evidence across images rather than adding more individual-image explanations. AI initially suggested neuron-level exploration and averaged attribution heatmaps. We rejected these designs because they were too detailed for the research question or difficult to interpret across images with different poses and shapes.

Through iterative feedback, we developed **Global Visual Evidence**, which compares high-confidence animal images with reference Pokémon for their predicted classes. Numbered red boxes highlight the highest-ranked positive token-wise gradient × activation contributions to the target logit. The same image pairs can be inspected across the 12 transformer blocks, with an adjustable number of marked patches. The data loader was changed to read the existing species-labelled foreground images directly, without repeating background removal. A separate low-confidence gallery was removed because it did not provide a sufficiently useful comparison for this question. Tianxiang used ChatGPT to iterate on the code, patch visualizations and data loading, but decided which comparisons would answer the research question. Caching class probabilities and layer-wise explanations helped make repeated exploration practical.

#### Exceptional confidence within a species

Tianxiang proposed a second global investigation: find cases where most animals of a species have low predicted probability for a particular Pokémon, but a small number have exceptionally high probability for that same class.

The first AI-generated implementation counted rare Top-1 labels, which did not answer this question. After human correction, the implementation was revised to use full class probability vectors and compare the same target Pokémon probability across the species. The resulting **Exceptional Confidence** view compares an exceptional animal, a correctly classified reference Pokémon and a typical animal of the same species selected near the median target probability. All three are explained with respect to the same target class, and the block selector supports layer-wise comparison. AI also helped implement a marked-patch masking test with random-patch controls as an optional sensitivity check. The implementation is not itself evidence that the highlighted patches are causally decisive; measured masking results would be needed to support a stronger claim.

The initial screening thresholds returned zero eligible cases despite the dataset scan being complete. We examined the filtering criteria and discussed relaxing them. A later dashboard run displayed three eligible exceptional images. For example, one of 90 rabbits received 84.3% probability for Piloswine, whereas the median target probability among the remaining rabbits was 0.04%. One of 90 dogs received 82.9% probability for Mightyena, compared with a remaining-sample median of 0.78%. These are dataset-relative candidates for further explanation, not evidence that any particular visual feature caused the predictions. A ranking-based alternative was discussed but was not confirmed as implemented.

We also considered combining an animal and a Pokémon into a single input. We decided not to pursue this experiment because the model is a single-label classifier and a composite input would introduce additional changes in scale, position and composition, making interpretation less direct.

#### Presentation and communication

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

AI also occasionally treated a particular layer or visual feature as decisive based on limited evidence. For example, AI suggested that some block 10 examples showed more distinctive structures than block 6. We treated this as a qualitative hypothesis rather than a general result. We therefore distinguished visual observations from hypotheses. Highlighted regions are attribution estimates, not literal attention or causal proof. A fixed number of marked patches does not establish that attribution becomes more concentrated in later layers. Masking changes the input and should be interpreted as a sensitivity check, not definitive causal evidence. Reference selection, the displayed examples and the outlier thresholds can also influence the patterns observed.

Human intervention was particularly important when defining the texture-versus-shape hypothesis, selecting examples, rejecting unhelpful visualisations, correcting the fixed-target outlier definition, interpreting results and choosing presentation priorities. We remained responsible for methodology and interpretation; AI was a tool for implementation and exploration, not an independent authority on our findings.

## Comparison of the two workflows and role switching

In Phase II, the human-only pair explored cosine-similarity heatmaps, LIME and Xplique methods. Their presentation describes how adjusting LIME's segmentation parameters improved interpretability and how perturbation-based methods such as RISE, Sobol attribution and occlusion produced clearer explanations in their examples than the gradient-based methods they examined. The AI-assisted pair instead focused on integrating several explanation techniques, layer-wise exploration and comparisons across images into a single interactive dashboard. The two directions were complementary: one compared alternative explainers, while the other made it easier to follow a research question across layers and samples. Both required human judgment when interpreting visual evidence. These differences do not establish that one workflow produces more accurate explanations.

Our reflection slides also describe an asymmetry when switching roles. The transition from AI-assisted Phase I to human-only Phase II was reported as difficult because the pair had to work with earlier AI-generated outputs. The transition from human-only Phase I to AI-assisted Phase II was reported as less problematic. This highlights a practical cost of AI-generated work: code and analytical decisions need to remain understandable and maintainable without relying on the agent.

AI helped accelerate implementation and broaden exploration, but it also produced large outputs, sometimes led the decision-making process and introduced additional verification work. We did not record comparable development times or evaluate both pairs using a common explanation-quality metric, so we cannot quantify the time saved or rank the workflows.

## Emerging best practices

- Start with human-defined research questions and hypotheses rather than asking AI to generate more features.
- Specify data sources, comparison groups, target classes and intended interactions before implementation.
- Use AI to implement and compare alternatives, but test generated code on actual data and inspect the visual outputs.
- Give short, specific feedback and request corrections instead of accepting the first implementation.
- Verify numerical and visual claims, distinguish observations from hypotheses and avoid unsupported causal interpretations.
- Keep a chronological record of prompts, decisions and failures.
- Remove redundant visualisations and stop adding features when the research questions are adequately addressed.
- Manually review AI-generated documentation and presentation text.
- Keep generated code and the reasons for analytical decisions understandable to teammates, especially when handing work over to a human-only workflow.

## Conclusion

Overall, AI was most useful for rapid implementation, debugging support and iterative visualisation design. It enabled us to extend individual-image analysis into an interactive, cross-layer and within-species investigation. It was less reliable for methodological judgement, interpretation and deciding which results deserved presentation time. Human feedback and verification were essential throughout.

## Supporting records

- `ai_reflection_midpoint.md` — Phase I reflection.
- `ai-interactions/` — detailed AI interaction records from both phases, including Tianxiang's `phase2-global-dashboard.md`.
- `docs/ai-interaction-log.md` — Christopher's detailed Phase II chronology, as referenced in the team summary.
- `PhaseII_AI_INTERACTION_SUMMARY.md` — combined Phase II collaboration summary.
- Final presentation — Phase I and Phase II findings and AI4Vis reflection slides.

The representative prompts in this report are condensed or translated; the detailed interaction records remain the supporting evidence for specific implementation decisions. Phase I and the human-only Phase II comparison are based on the available presentation slides, rather than a reconstruction of undocumented interactions.

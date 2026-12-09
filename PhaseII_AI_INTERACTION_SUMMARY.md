# Summary of our AI-assisted Phase II work

**Phase II AI team: Christopher Fichtel and Tianxiang Guo**

We used AI mainly to turn our own ideas into working code and to test whether those ideas were technically and visually convincing. The research questions came from Phase I and from explanation and visualisation methods discussed in the lectures, not from AI alone. Typical prompts asked for an OpenSpec plan, reusable implementation modules, a Grad-CAM and occlusion analysis, nearest-neighbour explanations, a layer-wise dashboard, or a short first presentation draft. We reviewed all generated code and figures and kept the parts that fit our research questions.

## How AI influenced our decisions

The Phase II process was a sequence of proposals, implementation and human review. AI helped us create the representative gallery, Grad-CAM and occlusion, the embedding cache, region matching and the Streamlit dashboard. It also showed us alternative implementations much faster than manual coding would have allowed.

Some suggestions were accepted. The split into the questions “where does it look?”, “what does it see?” and “how does the answer develop across layers?” became the structure of our notebook and dashboard. Token-wise Grad-CAM weighting and mean-colour occlusion were also kept after testing produced more informative maps. The same was true for block 10 as a practical default for patch-region matching, caching per image and block to make the dashboard responsive, and moving sliders next to the visualisations they controlled.

Other suggestions were modified or rejected. Our first probability-drop and white-fill occlusion design produced nearly flat maps for highly confident predictions, so we changed it to log-probability drop and mean-colour filling. The initial claim that block 10 was the “best” transformer block was rejected after a 12-block comparison showed that several neighbouring blocks agreed similarly with occlusion. Block 10 was therefore retained only as a useful default. Early-layer nearest-neighbour results were not presented as meaningful findings because nearly every Pokémon was equally similar. We also removed redundant plots when they did not reveal a distinct finding.

AI also prepared an initial draft of the presentation instructions and slide structure. We used this as a starting point, but then manually shortened it, corrected overconfident claims, selected the strongest figures and adapted the final storyline.

Important prompts included requests to “open the black box” with Grad-CAM and occlusion, to build an upload-and-explore dashboard, to compare all transformer blocks instead of only a few, to explain why block 10 was used, and to revise the final presentation after direct feedback. We also gave short correction prompts such as “the maps are flat,” “the sliders belong next to their sections,” “the early-layer result is misleading,” “finish the remaining tasks,” and “make the presentation shorter.” These prompts changed both implementation and interpretation.

## Failures and limitations

The main failure pattern was that AI could produce plausible code or text that looked convincing but was not sufficiently supported. It sometimes made strong claims from limited evidence, for example that a particular block or feature was optimal or decisive. It could also implement something technically but miss the visual or analytical purpose, as happened with flat occlusion maps, background-dominated region matches and unclear dashboard layouts.

Implementation failures included an incorrect forward hook that disturbed the model output, incorrect image-grid assumptions and notebook conflicts with an open VS Code copy. These issues showed that generated code must be run and that visual output must be checked. AI could also add unnecessary detail or alternative methods without deciding whether they were relevant to the presentation.

Human intervention was therefore important in defining the texture-versus-shape hypothesis, selecting gallery examples, judging the evidence, correcting unsupported claims and deciding what to omit. We remained responsible for the methodology and interpretation; AI was a tool for implementation and verification, not an independent analyst.

## Emerging best practices

Effective use of AI developed through short, specific feedback. Prompts such as “the maps are flat,” “the slider belongs next to the neighbours,” or “the early-layer result is misleading” led to better corrections than vague requests for a complete result. We also found it useful to ask for alternatives, test them on real examples and verify numerical or visual claims before keeping them.

Our emerging best practices are:

- Start with human-defined questions and hypotheses.
- Use AI to implement and compare alternatives, not to decide the final meaning.
- Inspect the code, numbers and images produced by AI rather than trusting the narrative alone.
- Give concrete feedback and request corrections rather than accepting the first implementation.
- Keep a chronological record of prompts and decisions, including failures.
- Avoid strong claims unless the evidence supports them.
- Stop once the project has enough clear, distinct findings instead of generating more plots unnecessarily.
- Manually review and refine AI-generated documentation and presentation text.

Overall, AI was most useful for rapid implementation and iteration. It saved substantial coding time and made it possible to build an explorable dashboard alongside our static analysis. It was least reliable for methodological judgement and presentation priority, so we kept final control of the questions, evidence and conclusions. The detailed chronology and additional examples are recorded in `docs/ai-interaction-log.md`.

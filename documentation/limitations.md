# Limitations (read before quoting any result)

1. **Only detection is a trained deep-learning model.** Segmentation (GrabCut) and colour extraction are classical algorithms
   and the advice is rule-based text. Attributes, outfit compatibility and recommendations do not exist, and visual search is not available as a page yet.
2. **Colour is read from a GrabCut mask inside the box** (or from the box centre when no usable mask exists), so background,
   skin and neighbouring clothes can still leak in when the mask is wrong. Examples seen before masks were added:
   a navy suit read as black, sandals read as brown or rust (skin). Whether masks fix these was not measured. For small items that sit on skin (glasses, watch,
   glove, headband, tights, sock) skin-like pixels are ignored and the colour is reported as "unknown" when too little is
   left. Shoes are not filtered. A proper fix needs segmentation masks.
3. **Colour names are subjective** and limited to a 35-colour palette. Colour accuracy was never measured.
4. **The detector knows 27 Fashionpedia classes.** Clothing outside them (for example kurta, shalwar, dupatta) is mapped
   to the nearest known class, so labels for such garments are unreliable.
5. **Small accessories are detected poorly** (belt, watch, sock, scarf, headband: mAP50-95 between 0.12 and 0.31).
6. **Rare classes cannot be judged** (cape 10, leg warmer 6, umbrella 1 test examples).
7. **Training was cut short** at 27 of 30 epochs and run once; no hyper-parameter tuning and no model comparison.
8. **The test split is not fully independent** of the training data (same dataset, no group information).
9. **The advice is generic.** It is produced by templates from detected items and colours, not by a language model, and
   it can suggest things that are already visible in the photo. It is not fashion expertise.
10. **Single person per photo is assumed.** Several people in one image are not separated.
11. **Demo fallback.** Without `weights/best.pt` the app uses a GrabCut heuristic with fixed placeholder confidences and
    labels itself "Demo detector".
12. **GrabCut is a weak segmenter.** It separates a garment from its background only by colour, so it struggles when garment and
    background look alike (a cream outfit on a cream wall) and when garments overlap (jacket over shirt). For garments that
    fill their box (dresses, trousers) the plain box is already a strong mask. Its score is measured against Fashionpedia's
    ground-truth masks with ground-truth boxes as input (mean IoU 0.64 against 0.54 for the plain box); with the detector's own
    boxes it would be lower. It fell back to the box on 32% of garments, and takes a median of 80 ms (P95 533 ms) per mask on a
    laptop CPU, so a photo with many garments can take up to about a second longer (observed segmentation stage: 209 to 1,133 ms; whole scans 843 to 2,298 ms).
    In a few photos inspected by eye the outlines followed clean-background garments well, but were rough for a cream coat
    against a light wall; this is anecdotal, not a measurement.
13. **Security and engineering gaps** are listed in `security.md`.
14. **Embeddings are pretrained general-purpose CLIP models**, not fine-tuned on fashion data. They are evaluated only for
    category-level agreement (a result is relevant when it has the same Fashionpedia category), which is an easy criterion and
    says little about fine-grained similarity such as style, fit or pattern. Visual similarity is not outfit compatibility.

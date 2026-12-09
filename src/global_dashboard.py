"""Layer-wise global comparison and within-species confidence outliers."""
from collections import Counter
from pathlib import Path
import streamlit as st
from src.visual_evidence import (
    animal_inventory, pokemon_inventory, open_input, keyed, model_key, Cache,
    predict_missing, with_predictions, make_high_pairs, make_outlier_pairs,
    prepare_cams, annotate, label_ids, target_row, cam_key, occlusion_check,
)


def _image(cell, row, heading, cache, block, top):
    with cell:
        st.markdown(f'**{heading}**')
        try:
            img = open_input(row)
            maps = cache.get_cam(cam_key(row))
            if maps is None:
                img.thumbnail((320, 320))
                st.image(img, use_container_width=True)
                st.caption('Click Prepare to calculate evidence.')
            else:
                marked, n = annotate(img, maps[block-1], top)
                st.image(marked, use_container_width=True)
                if n == 0: st.caption('No positive evidence at this block.')
            st.caption(f'{row["label"]} · P({row["target_label"]}) = {row["target_probability"]:.1%}')
            if row['predicted'] != row['target_label']:
                st.caption(f'Top-1: {row["predicted"]} ({row["confidence"]:.1%})')
            if row['kind'] == 'animal': st.caption(row['name'].split('/')[-1])
        except (OSError, ValueError) as e:
            st.warning(f'Image unavailable: {e}')


def _test(model, processor, row, cache, block, top, prefix):
    maps = cache.get_cam(cam_key(row))
    if maps is None: return
    key = f'{prefix}:{cam_key(row)}:{block}:{top}'
    if st.button('Test marked patches', key=key):
        try:
            with st.spinner('Hiding marked and random patches…'):
                st.session_state[key+'_result'] = occlusion_check(model, processor, row, maps[block-1], top)
        except (RuntimeError, ValueError, OSError) as exc:
            st.warning(f'Patch test failed: {exc}')
    if key+'_result' in st.session_state:
        result = st.session_state[key+'_result']
        if result is None:
            st.caption('Not enough positive / unmarked patches to test.')
        else:
            st.caption(f'Target probability: {result["before"]:.1%} → {result["marked"]:.1%} after hiding {result["n"]} marked patches; '
                       f'{result["random"]:.1%} after hiding the same number of random unmarked patches (mean of 5).')


def render_global_attribution(model, processor, bank, gallery, root):
    st.header('Layer-wise Global Evidence')
    st.caption('Compare foreground animals and Pokémon at the same transformer block. Find exceptional confidence within each animal species.')
    base = Path(root) / 'assets' / 'animal' / 'fg_classified'
    raw_animals = animal_inventory(base)
    pokemon = keyed(pokemon_inventory(bank, root))
    animals = keyed(raw_animals)
    if not animals or not pokemon:
        st.warning(f'Found {len(animals)} animals and {len(pokemon)} Pokémon. Expected assets/animal/fg_classified/<species>/<image>.')
        return
    species_counts = Counter(a['label'] for a in raw_animals)
    species_names = sorted(species_counts)
    with st.expander('Dataset', expanded=False):
        st.caption(f'{len(animals):,} animal images in {len(species_names)} folders · {len(pokemon):,} Pokémon images. No additional segmentation. Transparent areas are composited onto white.')
        st.caption(str(base))
        try:
            preview = open_input(animals[0]); preview.thumbnail((200,200))
            st.image(preview, caption=animals[0]['name'], width=180)
        except (OSError, ValueError) as e: st.warning(f'Preview unavailable: {e}')
    cache = Cache(Path(root)/'data'/'visual_evidence_cache'/(model_key(model, processor)+'.sqlite3'))
    try:
        a,b,c = st.columns([2,1,1])
        block = a.slider('Transformer block',1,model.config.num_hidden_layers,min(10,model.config.num_hidden_layers),key='ev2_block')
        top = b.selectbox('Marked patches',[1,3,5,10],index=2,key='ev2_top')
        limit = c.selectbox('Examples per section',[4,8,12,20],index=1,key='ev2_limit')
        a,b = st.columns(2)
        species = a.selectbox('Animal species',['All species']+species_names,key='ev2_species')
        high = b.slider('High confidence ≥ (%)',60,99,80,key='ev2_high')/100
        with st.expander('Outlier criteria', expanded=False):
            a,b,c = st.columns(3)
            threshold = a.slider('Exceptional confidence ≥ (%)',80,99,90,key='ev2_exception')/100
            max_count = b.selectbox('Maximum exceptional images',[1,2,3,5],index=2,key='ev2_count')
            rest_max = c.slider('Other images: P90 ≤ (%)',5,50,30,key='ev2_p90')/100
            st.caption('At least 10 images of a species; exceptional images must also be ≤10% of that species. P90 means 90% of the remaining images have target probability at or below this value. All target probabilities count, not just Top-1 predictions.')
        known = cache.predictions()
        st.caption(f'Scanned {sum(r["key"] in known for r in animals):,}/{len(animals):,} animals · {sum(r["key"] in known for r in pokemon):,}/{len(pokemon):,} Pokémon')
        run = st.button('Prepare / update comparisons', type='primary', key='ev2_prepare')
        if run:
            progress = st.progress(0, text='Scanning full class probabilities…')
            try:
                skipped = predict_missing(model, processor, animals+pokemon, cache,
                    progress=lambda i,t:progress.progress(i/t,text=f'Scanning {i:,}/{t:,} images'))
                if skipped: st.warning(f'{len(skipped)} unreadable images skipped. First: {skipped[0][0]}. Incomplete animal classes are excluded from outlier detection.')
                known = cache.predictions()
            except Exception as e:
                st.error(f'Scan stopped: {e}. Completed batches are cached; retry to resume.'); return
            finally: progress.empty()
        ap = with_predictions(animals, known); pp = with_predictions(pokemon, known)
        if not ap or not pp:
            st.info('Prepare comparisons once. Full class probabilities and layer evidence are saved to disk; no training.'); return
        if len(ap) != len(raw_animals) or len(pp) != len(pokemon):
            st.warning('Scan incomplete. Outliers require a fully scanned animal folder; Pokémon references may be incomplete.')
        ids = label_ids(model)
        scoped = [r for r in ap if species == 'All species' or r['label'] == species]
        out_pairs, out_counts = make_outlier_pairs(scoped, pp, ids, high=threshold, limit=limit,
            rare_max_count=max_count, rest_p90_max=rest_max, expected_counts=species_counts)
        # Avoid displaying the same detected exceptional image in both sections.
        regular = [r for r in scoped if r['key'] not in out_counts['candidate_keys']]
        high_pairs, high_counts = make_high_pairs(regular, pp, high=high, limit=limit)
        prepared_high = []
        for animal,poke,meta in high_pairs:
            j = ids[animal['predicted'].strip().casefold()]
            prepared_high.append((target_row(animal,j,poke['label']),target_row(poke,j,poke['label'])))
        prepared_out = []
        for animal,poke,meta in out_pairs:
            j = meta['target_id']
            prepared_out.append((target_row(animal,j,poke['label']),target_row(poke,j,poke['label']),meta['control'],meta))
        rows = [r for pair in prepared_high for r in pair] + [r for item in prepared_out for r in item[:3]]
        if run and rows:
            progress = st.progress(0,text='Preparing evidence for every block…')
            try:
                prepare_cams(model,processor,rows,cache,progress=lambda i,t:progress.progress(i/t,text=f'Preparing {i}/{t} image-target pairs'))
            except Exception as e:
                st.error(f'Attribution stopped: {e}. Completed maps are cached; retry to resume.'); return
            finally: progress.empty()
        if any(cache.get_cam(cam_key(r)) is None for r in rows):
            st.info('Some newly selected images need preparation. Click Prepare once; changing blocks or patch count uses cached maps.')
        st.caption('Red boxes rank positive token-gradient × activation contributions to the specified target logit. They are not literal attention or causal proof. Block 12 can highlight background artefacts.')
        st.subheader('1. High-confidence shared visual evidence')
        st.caption(f'{high_counts["eligible"]:,} eligible high-confidence animals outside the detected outliers · showing {len(prepared_high)} pairs')
        if not prepared_high: st.info('No eligible pairs for this filter.')
        for start in range(0,len(prepared_high),2):
            for col,(animal,poke) in zip(st.columns(2),prepared_high[start:start+2]):
                with col.container(border=True):
                    left,right = st.columns(2)
                    _image(left,animal,'Animal',cache,block,top)
                    _image(right,poke,'Matched Pokémon',cache,block,top)
        st.subheader('2. Exceptional confidence within a species')
        st.caption(f'{out_counts["candidates"]:,} eligible exceptional images · showing {len(prepared_out)}. Compare the same target class across all three images.')
        if out_counts['excluded_classes']:
            st.caption('Excluded (incomplete or fewer than 10 images): '+', '.join(out_counts['excluded_classes']))
        if not prepared_out: st.info('No cases meet the criteria. Try adjusting the outlier criteria or use All species. No examples are fabricated.')
        for animal,poke,control,meta in prepared_out:
            with st.container(border=True):
                st.markdown(f'**{animal["label"].title()} → {meta["target_label"]} · {animal["target_probability"]:.1%}**')
                st.caption(f'Only {meta["count"]}/{meta["total"]} images of this species reach the exceptional threshold for this Pokémon. Other images: median {meta["median"]:.2%}, 90th percentile {meta["p90"]:.2%}.')
                left,middle,right = st.columns(3)
                _image(left,animal,'Exceptional animal',cache,block,top)
                _image(middle,poke,'Matched Pokémon',cache,block,top)
                _image(right,control,'Typical same-species control',cache,block,top)
                _test(model,processor,animal,cache,block,top,'outlier')
        st.caption('Pairs and confidence groups stay fixed across blocks. Outliers are dataset-relative candidates, not necessarily visually implausible. References require correct Top-1 Pokémon predictions ≥80%; the typical control is nearest the median target probability. Masking introduces a new input and is only a sensitivity check.')
    finally: cache.close()

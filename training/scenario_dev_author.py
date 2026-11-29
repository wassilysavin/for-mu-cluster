"""Freeze developer-authored open DEV dialogues from public registry bindings."""

import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from data_tools.transfer_contract import transferRegistry
from data_tools.transfer_split import normalize
from training.scenario_dev import ASSET, REGISTRY, SEMANTIC_FAMILIES, dialogue, pair_key

# Each specialised question addresses the indicated binding in the public executable registry.
# Name and question ID together disambiguate historical conditional versions of a meaning.
QUESTIONS = """
get_custom_component_units q0421 My custom file holds the sigma array. Which physical unit should its entries use?
compare_parameters q0009 I have distinct input and output roots. How do BIDS.basepath and results.basepath differ?
explain_sigma_default_applicability q0423 If sigmas.use_from_file is true, do the built-in count and both built-in sigma limits still participate?
get_value_guidance q0006 When I fill BIDS.basepath, should I point it at the dataset root or the derivatives folder?
get_enable_guidance q0016 How would you decide whether to switch on BIDS.enable?
explain_value_form_acceptance q0085 Does binarization.threshold accept a non-integer decimal?
explain_item_count_limits q0090 Is there an upper limit on the number of concatenate_item entries I can supply?
explain_value_acceptance q0192 Could I put the literal all in individual.task?
explain_default_rationale q0132 Why did the example choose an odd number such as 101 for height?
explain_grid_density_guidance q0359 With refinement disabled, how dense should my initial search grid be?
explain_value_relation q0542 Is visual_field_radius supposed to exceed the stimulus visual_field?
describe_path_target q0003 Which contents should be present at the path I assign to BIDS.basepath?
explain_path_portability q0004 If the project moves between operating systems, will a relative or Windows-style BIDS.basepath work?
explain_path_failure q0005 What will GEM-pRF do if I point BIDS.basepath at a nonexistent location?
explain_bids_search_path q0007 How does the loader assemble its search location from BIDS.basepath and append_to_basepath?
explain_repeated_gpu_selection q0039 What is the consequence of listing the default GPU a second time under additional_available_gpus?
explain_gpu_visibility_mapping q0112 After setting CUDA_VISIBLE_DEVICES, how should I interpret the number in default_gpu?
explain_hrf_sampling_relationship q0120 How are the default HRF time grid and TR related during sampling?
explain_sigma_extent_relationship q0210 Does the configured stimulus visual field determine what I should use for max_sigma?
explain_grid_axis_geometry q0261 How does the horizontal candidate count translate into the spacing of horizontal coordinates?
explain_discovery_filter_relationship q0441 How do the space filter and input_file_extension filter interact during file discovery?
explain_parameter_ordering q0506 Does GEM-pRF require under_shoot_delay to come after peak_delay?
explain_parameter_equality q0130 When I enter stimulus height and width, must the two numbers agree?
explain_parameter_data_matching q0029 Should the XML TR equal the repetition time used for acquisition?
explain_run_timepoint_equality q0094 Must the runs I concatenate each contain the same number of time points?
explain_stimulus_timepoint_matching q0254 Does the original frame count have to divide evenly by num_frames_downsampled?
explain_measured_file_stimulus_requirement q0219 If I give measured_data_filepath several inputs, must they all use the same stimulus?
explain_stimulus_file_reuse q0480 Can I point several measured datasets at the same stimulus file?
compare_data_formats q0201 How do the .nii.gz and .gii choices differ as GEM-pRF inputs?
compare_fitting_methods q0356 What distinguishes the initial grid fit from the refinement fit?
compare_refinement_backend_results q0371 How do numerical results of refinement on a CPU compare with refinement on a GPU?
compare_run_modes q0403 What distinguishes individual processing from concatenated processing in this setup?
explain_section_applicability q0020 If I have BIDS enabled, does the fixed_paths section still apply?
explain_execution_hardware_requirement q0111 Can GEM-pRF run on a machine where no GPU is available?
explain_hemisphere_filter_applicability q0140 Does the hemi selector matter when measured files end in .nii.gz?
explain_required_temporal_settings q0150 With high temporal resolution switched on, which temporal settings must I supply?
explain_default_component_applicability q0169 When the HRF is read from file, does the default_hrf parameter group still apply?
explain_all_default_groups_applicability q0299 When optional_params.enable is true, what becomes of the default component settings?
explain_partial_custom_loading q0300 Can a single analysis read sigma values from file while keeping the other components at their defaults?
explain_outside_stimulus_candidates q0543 Are candidate receptive fields allowed outside the stimulus area?
describe_parameter_result_location q0008 If BIDS.basepath points to my dataset, where should I look for output?
describe_results_when_bids_enabled q0021 Where is the output placed when BIDS processing is enabled?
describe_result_backup q0397 With overwrite disabled, what happens to previous results on a rerun?
describe_debug_output q0564 If I enable write_debug_info, what extra information will be written and where?
get_configuration_location q0514 At what location in the XML should I set version?
explain_timing_correctness q0030 What consequences does an incorrect TR have for the analysis?
explain_result_impact q0066 Would changing batches alter my numerical estimates?
explain_batch_count_relation q0067 What happens if I request more batches than there are voxel or vertex signals?
explain_gpu_id_requirement q0109 What happens if the device number in default_gpu is unavailable on this machine?
explain_dataset_presence q0157 What happens if the HRF dataset key I specify is absent from the file?
explain_gpu_out_of_memory q0369 What happens if GPU memory is exhausted while GPU refinement is enabled?
explain_file_preservation q0396 If I turn on overwrite, do my old result files survive?
explain_unset_value q0031 If the XML TR is blank, can GEM-pRF obtain it from the measured data?
explain_multiple_items q0036 How do I specify several additional GPU IDs in one setup?
explain_concatenation_variation q0092 Can my concatenated entries be drawn from different tasks or sessions?
explain_resource_impact q0038 What difference do additional GPUs make to running time?
explain_debug_overhead q0565 Does writing debug information increase elapsed analysis time?
interpret_parameter_literals q0046 What does the literal all select in the analysis setting?
compare_label_literals q0047 For analysis, should my label be written as 01 or analysis-01?
explain_extent_convention q0529 Does visual_field describe the stimulus diameter or its radius?
explain_filename_format q0099 What will a result filename look like when custom_filename_postfix is supplied?
explain_component_sampling q0167 How fine should time sampling be in an HRF file?
explain_sigma_spacing q0273 How are num_sigmas candidates distributed between min_sigma and max_sigma?
explain_item_order q0055 When I specify append_to_basepath, does the folder order affect the search?
explain_stimulus_transformation q0076 What transformation does binarization perform on my stimulus?
explain_multi_file_handling q0176 If individual.run identifies multiple runs, will GEM-pRF fit them separately or average them?
explain_single_task_restriction q0191 Why does individual.task accept just one task at a time?
explain_result_directory q0378 Is results.basepath created for me when the output directory does not exist yet?
explain_stimulus_matching q0468 How does GEM-pRF associate each task with its stimulus file in stimulus.directory?
explain_configuration_migration q0517 Can an old XML be migrated just by editing its version number?
explain_generator_editability q0521 In the Configuration Generator, why is Config Version read-only?
explain_character_requirements q0101 Which characters may appear in my custom_filename_postfix?
get_file_requirements q0217 Which on-disk formats may I pass through measured_data_filepath?
explain_version_format q0513 How must I write the version string in a GEM-pRF XML file?
explain_identifier_lookup q0108 How do I discover the numeric device ID to enter for default_gpu?
explain_error_remedy q0221 The loader reports that the measured fMRI and stimulus timepoint counts differ. How should I address that error?
explain_hrf_normalization q0243 What normalization does GEM-pRF apply to the HRF?
explain_custom_file_creation q0307 How should I construct the custom HDF5 file for optional_params.filepath?
explain_installed_version_lookup q0519 Where can I look up which release of gemprf is installed?
explain_old_configuration_source q0520 Where can I find a configuration that belongs to an older gemprf release?
get_component_shape q0166 Which shape and format must the HRF array in my file have?
explain_hrf_shape_effect q0329 How does peak_disp influence the shape of the generated HRF?
explain_label_case_acceptance q0139 May I enter lowercase l or r for hemi?
explain_default_loading_under_xml_condition q0300 If the literal for optional_params.enable is anything other than False, how does that affect loading the default groups?
explain_grid_density_under_xml_condition q0359 How dense should the search grid be when the refinement-enable literal differs from True?
explain_gpu_oom_under_xml_condition q0369 With the GPU refinement literal different from False, how should I interpret a GPU out-of-memory failure?
explain_hrf_interval_change_effect q0115 What does increasing the start endpoint of default_hrf.t do, with no other timing constraints specified?
"""

BASIC = {
    "explain_purpose": "Which part of the analysis is {subject} intended to control?",
    "explain_code_usage": "Where does the implementation actually read {subject}?",
    "get_default_value": "I need the documented default for {subject}. What is it?",
    "get_units": "In which units should I interpret {subject}?",
    "get_allowed_values": "Which values does the loader recognise for {subject}?",
    "explain_case_sensitivity": "Does changing letter case change the meaning of the value for {subject}?",
    "explain_change_effect": "What changes if I {direction} {subject}?",
    "explain_boolean_effect": "How does GEM-pRF behave with {subject} set to {value}?",
    "explain_flag_literal_effect": 'What does the literal "{value}" do for {subject}?',
    "explain_conditional_applicability": "Does {subject} apply when {condition_subject} is {condition_value}?",
}


def atom_bank(source):
    named = {(name, qid): text for name, qid, text in
             (line.split(" ", 2) for line in QUESTIONS.strip().splitlines())}
    atoms = []
    for record in source["contracts"]["bindings"]:
        call = record["call"]
        name, args = call["name"], call["arguments"]
        question = named.get((name, record["knowledge_id"]))
        if question and any(a["question"] == question for a in atoms):
            continue
        if name in BASIC:
            question = BASIC[name].format(**args)
        if question:
            atoms.append({"question": question, "call": call, "source": record["knowledge_id"]})
    return atoms


def make_panel(registry=REGISTRY):
    raw = Path(registry).read_bytes()
    source = json.loads(raw)
    atoms = atom_bank(source)
    prior_pairs = set()
    with (Path(registry).parent / "week-train-v2.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            calls = json.loads(line).get("calls", [])
            prior_pairs.update(pair_key(a, b) for a, b in itertools.combinations(calls, 2))
    pairs = [(a, b) for a, b in itertools.combinations(range(len(atoms)), 2)
             if atoms[a]["source"] != atoms[b]["source"] and
             pair_key(atoms[a]["call"], atoms[b]["call"]) not in prior_pairs and
             int(pair_key(atoms[a]["call"], atoms[b]["call"])[:2], 16) % 4 == 0]
    rng = random.Random(684913)
    rng.shuffle(pairs)
    # Give rare scientific functions priority; sample each scientific decision pair only once.
    coverage = Counter()
    selected = []
    transcripts, primary_inputs = set(), set()
    for kind in SEMANTIC_FAMILIES:
        remaining = 64
        while remaining:
            variant = (64 - remaining) % 4
            pending = kind.startswith("pending")
            candidates = (i for i, (a, b) in enumerate(pairs)
                          if not pending or "explain_boolean_effect" in (atoms[a]["call"]["name"], atoms[b]["call"]["name"]))
            pool = list(itertools.islice(candidates, 256))
            if not pool:
                raise ValueError(f"Insufficient distinct candidates for {kind}")
            best = min(pool, key=lambda i: sum(coverage[atoms[k]["call"]["name"]] for k in pairs[i]))
            a, b = pairs.pop(best)
            if pending and atoms[b]["call"]["name"] == "explain_boolean_effect":
                a, b = b, a
            if not pending and rng.randrange(2):
                a, b = b, a
            turns, primary = dialogue(atoms[a], atoms[b], kind, variant)
            transcript = tuple(normalize(q) for q, _ in turns)
            prefix = transcript[:primary]
            if transcript in transcripts or prefix in primary_inputs:
                continue
            transcripts.add(transcript)
            primary_inputs.add(prefix)
            coverage.update((atoms[a]["call"]["name"], atoms[b]["call"]["name"]))
            selected.append({"atoms": [a, b], "design": kind, "variant": variant})
            remaining -= 1
    rng.shuffle(selected)
    return {"version": 1, "registry_fingerprint": transferRegistry(source).fingerprint(), "registry_file_sha256": hashlib.sha256(raw).hexdigest(),
            "source": "Public scientific bindings, separate DEV author, held-out unordered science pairs",
            "atoms": atoms, "scenarios": selected, "outside": outside_questions()}


def outside_questions():
    from training.scenario_outside import QUESTIONS as outside
    return outside.strip().splitlines()


if __name__ == "__main__":
    asset = make_panel()
    ASSET.write_text(json.dumps(asset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(ASSET, hashlib.sha256(ASSET.read_bytes()).hexdigest())

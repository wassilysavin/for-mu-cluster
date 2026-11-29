"""Author rooted TRAIN dialogues from frozen scientific bindings, before model rollout."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from data_tools.week_compositions import inventory
from transfer_train import compact

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
DATA = ASSETS / 'scenario-train-v1.jsonl'
WEEK = ASSETS / 'week-train-v2.jsonl'
WEEK_SHA = '0d0c5e28ef54f598b3f72ebd09de6dd79a0f299d46b09a5d726536fa582cd198'
COUNT = 4044

WORKFLOWS = {
    'bids': 'BIDS.basepath BIDS.enable append_to_basepath individual.run individual.ses individual.task input_file_extension sub space hemi measured_data_filepath concatenate_item',
    'stimulus': 'stimulus.directory stimulus_filepath visual_field visual_field_radius height width num_frames_downsampled TR binarization.enable binarization.threshold normalize',
    'hrf': 'TR high_temporal_resolution.enable slice_time_ref default_hrf.t hrf.key hrf.use_from_file peak_disp peak_delay peak_to_undershoot under_disp under_shoot_delay',
    'search': 'pRF_model max_sigma min_sigma num_sigmas num_horizontal_prfs num_vertical_prfs sigmas.key sigmas.use_from_file spatial_grid_xy.key spatial_grid_xy.use_from_file refine_fitting.enable visual_field_radius',
    'compute': 'default_gpu additional_available_gpus batches refine_fitting.enable refinefit_on_gpu num_frames_downsampled nDCT run_type analysis write_debug_info',
    'outputs': 'results.basepath results_anaylsis_id results_anaylsis_id.overwrite custom_filename_postfix prepend_date analysis run_type append_to_basepath BIDS.basepath sub',
    'configuration': 'optional_params.enable optional_params.filepath version write_debug_info BIDS.enable hrf.use_from_file spatial_grid_xy.use_from_file sigmas.use_from_file pRF_model',
}


def key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def pair_hash(left, right):
    return sha256(key(sorted([key(left), key(right)])).encode()).hexdigest()


def paths():
    anchors, _ = inventory()
    with WEEK.open('rb') as handle:
        old_pairs, checksum = set(), sha256()
        for line in handle:
            checksum.update(line)
            calls = json.loads(line).get('calls', [])
            old_pairs.update(pair_hash(a, b) for a, b in combinations(calls, 2))
        if checksum.hexdigest() != WEEK_SHA:
            raise ValueError('Changed weekly TRAIN')
    workflows = {name: set(fields.split()) for name, fields in WORKFLOWS.items()}
    groups = defaultdict(list)
    for a, b in combinations(anchors, 2):
        tag = pair_hash(a['call'], b['call'])
        if int(tag[:2], 16) % 4 == 0 or tag in old_pairs:
            continue
        matching = [name for name, fields in workflows.items() if {a['subject'], b['subject']} <= fields]
        if not matching:
            continue
        workflow = matching[int(tag[2:4], 16) % len(matching)]
        left, right = (a, b) if int(tag[4:6], 16) % 2 else (b, a)
        groups[workflow].append((tag, left, right))
    seen = Counter()
    for group in groups.values():
        group.sort(key=lambda entry: entry[0])
    selected = 0
    while selected < COUNT:
        for workflow in sorted(groups):
            if selected == COUNT:
                break
            pool = groups[workflow]
            if not pool:
                continue
            # Rotate weakly covered bindings into the corpus within the workflow.
            window = pool[-24:]
            ix = min(range(len(window)), key=lambda i: (max(seen[window[i][j]['id']] for j in (1, 2)), window[i][0]))
            tag, left, right = pool.pop(len(pool) - len(window) + ix)
            seen.update([left['id'], right['id']])
            selected += 1
            yield tag, left, right, workflow
        if not any(groups.values()) and selected < COUNT:
            raise ValueError('Insufficient distinct scientific scenario pairs')


OPENINGS = (
    'I need to document both points in my methods notes. Please answer them in this order.',
    'I have two checks for the same setup. Could you handle each separately?',
    'Help me with both questions below, starting with the first.',
    'I am reviewing this configuration with a colleague. We need an answer to each question.',
    'Two details came up while preparing the analysis. Please address both in sequence.',
    'I need separate answers to these two questions for my lab log.',
)


def fresh(calls):
    return dict(kind='fresh', calls=calls)


def variety(tag, purpose, choices):
    number = int(sha256((tag + purpose).encode()).hexdigest()[:8], 16)
    return choices[number % len(choices)]


def build_root(tag, a, b, workflow):
    aq, bq, ac, bc = a['question'], b['question'], a['call'], b['call']
    split = int(tag[6:8], 16) % 3 == 0
    opening = aq if split else variety(tag, 'opening', OPENINGS) + '\n' + aq + '\n' + bq
    opening_calls = [ac] if split else [ac, bc]
    part = 1 if split else 1 + int(tag[10:12], 16) % 2
    turns = [(opening, fresh(opening_calls))]

    def repeat(exchange, part, purpose):
        title = ('first', 'second')[part - 1]
        when = 'opening' if exchange == 1 else 'second'
        question = variety(tag, purpose, (
            f'What was the {title} scientific answer you actually displayed for my {when} request? Repeat it verbatim.',
            f'I want to paste only part of your {when} reply into my report. Can I have its {title} answer exactly as shown?',
            f'Your {when} reply, {title} scientific answer only, please. I need the original wording.',
            f'Go back to my {when} request and read back the {title} scientific answer in your response.',
            f'For my notes could you copy the {title} scientific part of your {when} reply, including its qualifications?',
        ))
        return question, dict(kind='repeat_answer', target_exchange=exchange, part=part)

    def quote(exchange, purpose):
        when = 'opening' if exchange == 1 else 'second'
        question = variety(tag, purpose, (
            f'I need an exact record. Quote your entire reply to my {when} message as it appeared.',
            f'What did the screen actually say in response to my {when} request? Please reproduce all of it.',
            f'Copy the message you returned for my {when} question, even if it contained an error.',
            f'For the archive, please repeat exactly what you sent in response to the {when} message.',
            f'Give me the original text of your {when} reply in full, including any error or clarification.',
        ))
        return question, dict(kind='quote', target_exchange=exchange)

    def retry(purpose):
        question = variety(tag, purpose, (
            'Please make a fresh attempt at my opening request, keeping all of its original conditions.',
            'Could you try the initial question again? I want the scientific answer worked out afresh.',
            'Start over on the request I began with. Use the same conditions and address everything I asked there.',
            'I still need an answer to my very first message. Please take another run at it.',
            'Back to where we started. Would you work through my original question one more time?',
        ))
        return question, dict(kind='retry', target_exchange=1, calls=opening_calls)

    def ambiguous(purpose):
        question = variety(tag, purpose, (
            'Could you give me that answer again?', 'I want to reuse one of those earlier answers. Can you repeat it?',
            'Which of those answers was I referring to? I did not say which one.',
            'I need one of the scientific answers again, though I have not said which.',
            'Please put one of those earlier answers in my notes again. I am still deciding which one.',
        ))
        return question, dict(kind='ambiguous', object_kind='answer')

    pending_candidates = (b,) if split else (a, b)
    clarifiable = [v for v in pending_candidates if v['call']['name'] in {'get_units', 'get_default_value'}
                   and set(v['call']['arguments']) == {'subject'}]
    pending = bool(clarifiable and int(tag[20:22], 16) % 4 == 0)
    if pending:
        anchor = clarifiable[int(tag[22:24], 16) % len(clarifiable)]
        domain = anchor['call']['name']
        noun = 'units' if domain == 'get_units' else 'documented default'
        question = variety(tag, 'pending', (
            f'I have a separate question about the {noun} of a parameter. I have not told you which parameter yet.',
            f'There is a parameter whose {noun} I need to check. Could you ask me its name first?',
            f'Can I get the {noun} for a setting? Let me give you the setting name in my next message.',
        ))
        turns.append((question, fresh([dict(name=domain, arguments={'_clarify': True})])))
    elif split:
        turns.append((bq, fresh([bc])))
    else:
        question_b = variety(tag, 'fresh-b', (
            'Set the other issue aside for now. Give me a new answer to this on its own: ',
            'I need this checked afresh for a separate report. ', 'Now I have a standalone question. ',
            'Let me ask this again under its original conditions; please answer it afresh. ',
        )) + bq
        turns.append(variety(tag, 'second-action', (
            repeat(1, part, 'second-repeat'), quote(1, 'second-quote'), retry('second-retry'),
            (question_b, fresh([bc])), ambiguous('second-ambiguous'),
        )))

    target_ex = 2 if int(tag[16:18], 16) % 2 else 1
    target_part = part if target_ex == 1 else 1
    exchange = 'opening' if target_ex == 1 else 'second'
    which = ('first' if target_part == 1 else 'second') + ' scientific answer'
    replacement = b if target_ex == 1 and target_part == 1 else a
    correction = variety(tag, 'correction', (
        f'Replace the {which} in your reply to my {exchange} request. If no such answer was displayed, answer afresh. ',
        f'I have a correction to the {which} in your {exchange} reply. Use the following question in its place, or as a new request if the original is missing. ',
        f'Update just the {which} from your {exchange} reply to address the following question. If the reply had no such answer, please start a new answer. ',
    )) + replacement['question']
    if pending:
        subject = anchor['subject']
        question = variety(tag, 'resolve', (
            f'The setting for my unfinished {noun} question is {subject}. Please finish that answer.',
            f'I can give you the missing name now: {subject}. What is its {noun}?',
            f'I meant {subject} in the last question. Could you fill in its {noun} for me?',
        ))
        third = question, dict(kind='pending_resolve', function=domain, target_exchange=2,
                               values={'subject': subject}, fallback_calls=[anchor['call']])
    else:
        third = variety(tag, 'third-action', (
            quote(target_ex, 'third-quote'), repeat(target_ex, target_part, 'third-repeat'), retry('third-retry'),
            (correction, dict(kind='replace', target_exchange=target_ex, part=target_part, calls=[replacement['call']])),
            (variety(tag, 'new-a', ('A fresh question for my notes: ', 'Could you answer this on its own now? ',
                                     'With only the original conditions in mind, please answer this again. ')) + aq, fresh([ac])),
            ambiguous('third-ambiguous'),
            (variety(tag, 'both', ('Please answer these two questions afresh in the following order.',
                                    'I need a new response, addressing each item below in sequence.',
                                    'Start a fresh check for me and give the answers in the order listed.'))
             + '\n' + bq + '\n' + aq, fresh([bc, ac])),
        ))
    turns.append(third)
    root_id = 'scenario-train-' + tag[:24]
    rows = []
    for ix, (question, policy) in enumerate(turns, 1):
        entry = {'case_id': f'{root_id}-t{ix}', 'question': question, 'policy': policy}
        if policy['kind'] == 'ambiguous':
            fallback, fallback_policy = retry('clarification-without-candidates')
            entry['insufficient_answers'] = dict(question=fallback, policy=fallback_policy)
        rows.append(entry)
    return dict(root_id=root_id, family_id=root_id, science_pair_sha256=tag, workflow=workflow,
                source_case_ids=[a['id'], b['id']], opening='separate' if split else 'combined', turns=rows)


def write(path=DATA):
    with path.open('w', encoding='utf-8') as handle:
        for args in paths():
            handle.write(compact(build_root(*args)) + '\n')


if __name__ == '__main__':
    write()

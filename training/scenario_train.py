"""Verify scenario TRAIN specifications and materialize targets on observed 7991 histories."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

from data_tools.common import registry as train_registry, runtime
from data_tools.transfer_split import normalize
from evaluation.actual_history import createActualHistoryHarness
from evaluation.history_train import renderPrompt
from extended_train import choose_control, stratum
from training import scenario_roots as corpus
from transfer_train import compact, digest
import week_train

TRAIN_SHA = 'f5a6d4297fa296d5416afcbf538415463f2f805f9c8267044c2481faec0407f2'
FORMAT = 'scenario-train-observed-v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_roots():
    require(digest(corpus.DATA) == TRAIN_SHA, 'Scenario TRAIN specification hash differs')
    with corpus.DATA.open(encoding='utf-8') as stream:
        roots = [json.loads(line) for line in stream]
    ids = {r['root_id'] for r in roots}
    pairs = [r['science_pair_sha256'] for r in roots]
    transcripts = {tuple(normalize(t['question']) for t in r['turns']) for r in roots}
    require(len(transcripts) == len(roots), 'Duplicate normalized three-question TRAIN dialogue')
    require(len(roots) == len(ids) == len(set(pairs)) == corpus.COUNT, 'Unexpected TRAIN root census')
    require(all(int(k[:2], 16) % 4 for k in pairs), 'A TRAIN root uses a DEV source pair')
    for root in roots:
        rid = root['root_id']
        require(rid == 'scenario-train-' + root['science_pair_sha256'][:24] and root['family_id'] == rid
                and [t['case_id'] for t in root['turns']] == [f'{rid}-t{i}' for i in (1, 2, 3)],
                'Invalid TRAIN root identity')
    return roots


def label(harness, turn, before):
    request = turn
    if 'insufficient_answers' in turn:
        distinct = {p['text'] for t in before['semantic']['turns'] for p in t['response_parts'] if p['kind'] == 'answer'}
        if len(distinct) < 2:
            request = {**turn, **turn['insufficient_answers']}
        elif turn['question'] == 'Could you give me that answer again?':
            last_id = before['exchanges'][-1].get('semantic_turn_id')
            last = next((t for t in before['semantic']['turns'] if t['id'] == last_id), None)
            if last and len(last['response_parts']) == len(last['answers']) == 1:
                request = {**turn, 'policy': {'kind': 'repeat_answer',
                           'target_exchange': len(before['exchanges']), 'part': 1}}
    policy = request['policy']
    resolved = harness.resolve(request, before)
    if policy['kind'] == 'pending_resolve':
        ex = before['exchanges'][policy['target_exchange'] - 1]
        semantic = next((t for t in before['semantic']['turns'] if t['id'] == ex.get('semantic_turn_id')), {})
        visible_ids = {part['id'] for part in semantic.get('response_parts', ()) if part['kind'] == 'clarification'}
        candidates = [p for p in before['semantic']['pending'] if p['id'] in visible_ids and p['function'] == policy['function']]
        if not (len(candidates) == 1 and candidates[0].get('known') == {} and candidates[0].get('mode') == 'one'
                and set(candidates[0]['missing']) == set(policy['values']) and resolved['reference_targets'] == [candidates[0]['id']]):
            subject = policy['values']['subject']
            noun = 'units' if policy['function'] == 'get_units' else 'documented default'
            request = {**request, 'question': f'Let me ask a fresh question instead. What is the {noun} for {subject}?',
                       'policy': {'kind': 'fresh', 'calls': policy['fallback_calls']}}
            resolved = harness.resolve(request, before)
            resolved['branch'] = 'no_compatible_pending'
    return request, resolved


def apply_generation(registry, before, question, observed):
    from diagnostics.new_fit_workers import validate_ids
    ids = observed['raw_ids']
    validate_ids(ids)
    complete = ids[-1] == 50
    require(isinstance(observed['raw_text'], str) and observed.get('complete') is complete
            and observed.get('finish_reason') == ('complete_batch' if complete else 'length')
            and not observed.get('error'), 'Invalid TRAIN generation boundary')
    if complete:
        return runtime().applyModelOutput(registry, before, question, observed['raw_text'])
    return runtime().recordIncompleteModelOutput(registry, before, question, observed['raw_text'], ids)


def trajectory(root, registry):
    native = runtime()
    harness = createActualHistoryHarness(native)
    before = native.createSession(registry, {'dialogueVersion': 2, 'sessionId': 'local-session'})
    previous = None
    for turn in root['turns']:
        if (len(before['exchanges']) == 2 and before['exchanges'][-1]['outcome'] == 'error'
                and turn['policy']['kind'] == 'retry' and previous['policy']['kind'] == 'fresh'):
            turn = {**turn, 'question': 'Could you retry my second request with its original details?',
                    'policy': {'kind': 'retry', 'target_exchange': 2, 'calls': previous['policy']['calls']}}
        request, resolved = label(harness, turn, before)
        previous = request
        raw = yield before, request, resolved
        if isinstance(raw, str):  # CPU gold replay.
            before = native.applyModelOutput(registry, before, resolved['question'], raw)
        else:
            before = apply_generation(registry, before, resolved['question'], raw)


def walk(root, registry):
    """Emit the two prompts whose model responses establish this TRAIN root's history."""
    frames = trajectory(root, registry)
    frame = next(frames)
    for _ in range(2):
        before, turn, resolved = frame
        raw = yield turn['case_id'], renderPrompt(registry, runtime(), before, resolved['question'])
        require(isinstance(raw, dict), 'Missing observed model generation')
        frame = frames.send(raw)


def replay_ids(registry):
    """Stratify the old rows, then ensure every declared science function has a target."""
    groups = defaultdict(list)
    possibilities = defaultdict(list)
    names = {}
    keys = {}
    declared = {tool['name'] for tool in registry.tools}
    require(len(declared) == 97, 'Expected all 97 domain functions')
    checksum = sha256()
    with corpus.WEEK.open('rb') as handle:
        for line in handle:
            checksum.update(line)
            r = json.loads(line)
            if r['type'] != 'example':
                continue
            cid = r['case_id']
            keys[cid] = stratum(r)
            groups[keys[cid]].append(cid)
            names[cid] = {c['name'] for c in r['calls']} & declared
            for n in names[cid]:
                possibilities[n].append(cid)
    require(checksum.hexdigest() == corpus.WEEK_SHA, 'Changed weekly replay source')
    selected = {cid for cohort in choose_control(groups, size=corpus.COUNT).values() for cid in cohort}
    counts = Counter(n for cid in selected for n in names[cid])
    for name in sorted(declared - counts.keys()):
        if counts[name]:
            continue
        addition = min(possibilities[name])
        candidates = [c for c in selected if all(counts[k] > 1 for k in names[c])]
        removal = min(candidates, key=lambda c: (keys[c] != keys[addition], c))
        selected.remove(removal)
        selected.add(addition)
        counts.subtract(names[removal])
        counts.update(names[addition])
    require(len(selected) == corpus.COUNT and all(counts[n] for n in declared), 'Incomplete scientific replay')
    return selected


def verified_gold(registry, before, row, resolved):
    native = runtime()
    calls = resolved['allowed_batches'][0]
    raw = native.encodeCalls(calls)
    after = native.applyModelOutput(registry, before, resolved['question'], raw)
    require(after['exchanges'][-1]['outcome'] == 'committed' and native.decodeCalls(raw) == calls,
            f"Unexecutable TRAIN target in {row['case_id']}/{resolved['branch']}: {calls}")
    return raw, after


def audit():
    roots = load_roots()
    reg = train_registry()
    replay = replay_ids(reg)
    counts = Counter()
    openings, followups = set(), set()
    sources = set()
    anchors = {a['id']: a['call'] for a in corpus.inventory()[0]}
    for root in roots:
        a, b = (anchors[cid] for cid in root['source_case_ids'])
        requests = [c for t in root['turns'] for k in ('calls', 'fallback_calls') for c in t['policy'].get(k, [])]
        require(corpus.pair_hash(a, b) == root['science_pair_sha256'] and a in requests and b in requests,
                f"The authored dialogue omits a scientific anchor: {root['root_id']}")
        frames = trajectory(root, reg)
        before, row, resolved = next(frames)
        openings.add(resolved['question'])
        sources.update(root['source_case_ids'])
        for index in range(3):
            raw, _ = verified_gold(reg, before, row, resolved)
            counts[row['policy']['kind']] += 1
            if index:
                followups.add(resolved['question'])
            if index < 2:
                before, row, resolved = frames.send(raw)
    return {'sha256': TRAIN_SHA, 'scenario_roots': len(roots), 'new_training_turns': sum(counts.values()),
            'replay': len(replay), 'presentations': sum(counts.values()) + len(replay),
            'distinct_opening_questions': len(openings), 'distinct_followup_questions_on_gold': len(followups), 'source_science_anchors': len(sources),
            'workflows': dict(Counter(r['workflow'] for r in roots)), 'gold_script_policies': dict(counts),
            'domain_functions_in_replay': 97, 'scenario_provenance': 'composed from previously validated TRAIN anchors'}


def encode_native(tokenizer):
    # The added delimiter splits native tokenization at a deterministic boundary.
    delimiter = '<end_of_turn>'
    added = tokenizer.get_added_tokens_decoder()[tokenizer.token_to_id(delimiter)]
    require(added.content == delimiter and added.special and not (added.lstrip or added.rstrip or added.normalized),
            'Unexpected native tokenizer boundary')

    @lru_cache(maxsize=128)
    def prefix_ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def encode(data):
        prefix, marker, tail = data['model_input'].partition(week_train.USER_TURN)
        require(marker and week_train.USER_TURN not in tail, 'Invalid native developer boundary')
        suffix = marker + tail
        visible = tokenizer.encode(suffix, add_special_tokens=False).ids
        full = tokenizer.encode(suffix + data['target'], add_special_tokens=False).ids
        head = prefix_ids(prefix)
        require(full[:len(visible)] == visible and 0 < len(full) - len(visible) <= 512 and full[-1] == 50
                and len(head) + len(visible) + 512 <= 32768, f"Invalid native context in {data['case_id']}")
        return {'input_ids': head + full, 'prompt_tokens': len(head) + len(visible)}

    return encode


def observed_rows(root, registry, observations, tokenizer, encode, census, outcomes):
    frames = trajectory(root, registry)
    before, row, resolved = next(frames)
    for ix in range(3):
        cid, question = row['case_id'], resolved['question']
        prompt = renderPrompt(registry, runtime(), before, question)
        target, _ = verified_gold(registry, before, row, resolved)
        data = dict(case_id=cid, family_id=root['family_id'], group=row['policy']['kind'],
                    history_origin='parent_7991_observed' if ix else 'new_standalone',
                    ancestor_case_ids=root['source_case_ids'], question=question, calls=resolved['allowed_batches'][0],
                    target=target, model_input=prompt)
        seq = encode(data)
        packed, prefix, _, _ = week_train.pack('scenario', data, seq)
        packed.update(root_id=root['root_id'], branch=resolved['branch'])
        census[f"{data['group']}/{resolved['branch']}"] += 1
        if ix:
            exchange = before['exchanges'][-1]
            outcomes['parent_' + exchange['outcome']] += 1
            if exchange['outcome'] != 'committed':
                outcomes['parent_error_' + str(exchange['error_code'])] += 1
        if data['group'] == 'retry' and resolved['branch'] == 'failed':
            outcomes['supervised_retry_after_observed_failure'] += 1
        if resolved['reference_targets']:
            target_index = row['policy'].get('target_exchange')
            if target_index and before['exchanges'][target_index - 1].get('semantic_turn_id') not in (None, f't{target_index}'):
                outcomes['reference_after_exchange_turn_divergence'] += 1
        yield packed, prefix
        if ix < 2:
            observation = observations[cid]
            require(isinstance(observation['raw_text'], str) and observation['prompt_sha256'] == week_train.text_hash(prompt),
                    f'Parent TRAIN rollout input differs at {cid}')
            require(tokenizer.decode(observation['raw_ids'], skip_special_tokens=False) == observation['raw_text'],
                    f'Parent TRAIN observation text and generated IDs disagree at {cid}')
            before, row, resolved = frames.send(observation)


def replay_rows(selected):
    blocks, prefixes = [], {}
    with corpus.WEEK.open('rb') as stream:
        for line in stream:
            row = json.loads(line)
            if row['type'] == 'developer_blocks':
                blocks.extend(row['fragments'])
            elif row['type'] == 'developer_prefix':
                prefixes[row['sha256']] = '},{'.join(blocks[ix] for ix in row['blocks'])
            elif row['type'] == 'example' and row['case_id'] in selected:
                yield row, prefixes[row['prefix']]


def written_records(handle, reserve):
    body = sha256()
    allowance = 0

    def write(obj):
        nonlocal allowance
        line = (compact(obj) + '\n').encode()
        if reserve and allowance < len(line):
            handle.flush()
            allowance = max(4 * 1024**2, len(line))
            reserve(allowance)
        allowance -= len(line)
        handle.write(line)
        body.update(line)
    return write, body


@contextmanager
def staging_file(path):
    # The coordinator holds the lease. A single partial file bounds restart space.
    staged = path.with_suffix('.partial')
    fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1,
                'Unsafe TRAIN staging file')
        stream.truncate(0)
        try:
            yield stream
            stream.flush()
            os.fsync(fd)
            os.replace(staged, path)
            parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            staged.unlink(missing_ok=True)


def create(path, roots, observations, binding, reserve):
    reg = train_registry()
    tokenizer = week_train.load_tokenizer()
    selected = replay_ids(reg)
    encode = encode_native(tokenizer)
    census, outcomes, seen, blocks = Counter(), Counter(), set(), {}
    with staging_file(path) as out:
        write, body = written_records(out, reserve)
        write({'type': 'manifest', 'format': FORMAT, 'binding': binding})
        def add(row, prefix):
            if row['prefix'] not in seen:
                require(week_train.text_hash(prefix) == row['prefix'], 'Changed developer contract in TRAIN')
                references, additions = [], []
                start = len(blocks)
                for fragment in prefix.split('},{'):
                    if fragment not in blocks:
                        blocks[fragment] = len(blocks)
                        additions.append(fragment)
                    references.append(blocks[fragment])
                if additions:
                    write({'type': 'developer_blocks', 'start': start, 'fragments': additions})
                write({'type': 'developer_prefix', 'sha256': row['prefix'], 'blocks': references})
                seen.add(row['prefix'])
            write(row)
        for count, root in enumerate(roots, 1):
            for row, prefix in observed_rows(root, reg, observations, tokenizer, encode, census, outcomes):
                add(row, prefix)
            if count % 512 == 0 or count == len(roots):
                print(f'TRAIN materialization: {count}/{len(roots)} observed dialogues', flush=True)
        for row, prefix in replay_rows(selected):
            add(row, prefix)
        require(outcomes['parent_committed'] + outcomes['parent_error'] == 2 * len(roots),
                'Incomplete observed TRAIN outcomes')
        write({'type': 'summary', 'body_sha256': body.hexdigest(), 'observed_policies': dict(census),
               'parent_outcomes': dict(outcomes)})


def schedules(path, binding, expected_ids):
    from week_compare import WeeklySchedule
    body, prefixes, index, blocks = sha256(), {}, {}, []
    with path.open('rb') as stream:
        manifest = stream.readline()
        require(json.loads(manifest) == {'type': 'manifest', 'format': FORMAT, 'binding': binding},
                'Materialized TRAIN refers to different model output or source')
        body.update(manifest)
        while True:
            pos = stream.tell()
            line = stream.readline()
            require(line, 'Truncated materialized TRAIN')
            row = json.loads(line)
            if row['type'] == 'summary':
                require(row['body_sha256'] == body.hexdigest() and not stream.read(1), 'Changed materialized TRAIN')
                census, outcomes = row['observed_policies'], row['parent_outcomes']
                break
            body.update(line)
            if row['type'] == 'developer_blocks':
                require(row['start'] == len(blocks), 'Changed prefix block sequence')
                blocks.extend(row['fragments'])
                continue
            if row['type'] == 'developer_prefix':
                text = '},{'.join(blocks[i] for i in row['blocks'])
                require(row['sha256'] not in prefixes and week_train.text_hash(text) == row['sha256'], 'Invalid TRAIN prefix')
                prefixes[row['sha256']] = text
                continue
            cid = row['case_id']
            prompt, target = row['prompt_tokens'], row['target_tokens']
            require(row['type'] == 'example' and row['split'] == 'train' and cid not in index and row['prefix'] in prefixes
                    and 0 < prompt <= 32768 - 512 and 0 < target <= 512, f'Invalid materialized TRAIN row {cid}')
            index[cid] = (cid, pos, prompt + target, sha256(line).digest(), target)
    require(index.keys() == expected_ids and sum(census.values()) == 3 * corpus.COUNT,
            'Materialized TRAIN has the wrong scenario or replay membership')
    ordered = sorted(index.values(), key=lambda item: week_train.text_hash(compact([1729, item[0]])))
    longest = sorted(ordered, key=lambda r: (-r[2], r[0]))[:4]
    targets = sorted(ordered, key=lambda r: (-r[4], r[0]))[:4]
    plans = {key: WeeklySchedule(path, rows, prefixes) for key, rows in [('new', ordered), ('pilot', longest + targets)]}
    exposure = dict(distinct_cases=len(ordered), presentations=len(ordered), scenario_roots=corpus.COUNT,
                    replay=corpus.COUNT, parent_responses=2 * corpus.COUNT, observed_policies=census,
                    parent_outcomes=outcomes,
                    prompt_tokens=sum(r[2] - r[4] for r in ordered), target_tokens=sum(r[4] for r in ordered),
                    schedule_sha256=plans['new'].sha256)
    return plans, exposure


def prepare(directory, observations, reserve=None):
    roots = load_roots()
    expected = {t['case_id'] for r in roots for t in r['turns'][:2]}
    require(set(observations) == expected, 'Missing or unexpected observed parent TRAIN rows')
    identity = sha256()
    for cid in sorted(observations):
        data = observations[cid]
        identity.update((compact([cid, data['prompt_sha256'], data['raw_ids'], data['raw_text'], data['complete'],
                                  data['finish_reason']]) + '\n').encode())
    binding = {'roots': TRAIN_SHA, 'replay_source': corpus.WEEK_SHA, 'observations': identity.hexdigest(),
               'author': digest(Path(__file__)), 'tokenizer': week_train.FROZEN['tokenizer.json']}
    path = Path(directory) / 'scenario-training.jsonl'
    if path.is_symlink():
        raise ValueError('Symlinked materialized TRAIN')
    if not path.exists():
        create(path, roots, observations, binding, reserve)
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Unexpected materialized TRAIN path')
    all_ids = {t['case_id'] for r in roots for t in r['turns']} | replay_ids(train_registry())
    return schedules(path, binding, all_ids)

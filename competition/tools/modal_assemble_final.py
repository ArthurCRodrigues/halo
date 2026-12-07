"""Package the final B002 rows into portable Halo datasets on Modal."""

import hashlib
import json
from pathlib import Path

import modal

ROOT = Path('/mnt/halo')
ROWS = ROOT / 'final/b002/rows'
DEST = ROOT / 'final/b002/halo-datasets'
EXPECTED = {
    'a': ('a137ca9178d8e6bf101d82e9f4afc085a2c83bb54ca2e97d1242d1753fc6c6c2', 4990),
    'b': ('ab57f1db8733dd51813451ade710e00f956b8c8a6694d897a925e131b6c78182', 3765),
}
try:
    CHECKOUT = Path(__file__).resolve().parents[2]
except IndexError:
    CHECKOUT = Path('/work')
volume = modal.Volume.from_name('halo-clips', create_if_missing=False, version=2)
image = (
    modal.Image.from_registry('public.ecr.aws/whitecircle/halo:hopper-1.3.0')
    .entrypoint([])
    .env({'PYTHONPATH': '/work', 'HF_HOME': '/mnt/halo/hf', 'HF_DATASETS_CACHE': '/mnt/halo/hf/datasets',
          'TMPDIR': '/mnt/halo/tmp', 'HALO_DATA_ROOT': '/mnt/halo'})
    .add_local_dir(str(CHECKOUT), '/work', ignore=['.git', '**/.git/**', '.env', '**/.env', '.aws', '**/.aws/**',
                                                  '.codex', '**/.codex/**', 'competition/data/**',
                                                  'competition/project/results/**'])
)
app = modal.App('halo-assemble-final', image=image)


@app.function(volumes={'/mnt/halo': volume}, cpu=4, memory=16384, timeout=3600)
def assemble():
    import datasets  # noqa: PLC0415

    rows = {}
    for name, (expected_hash, expected_count) in EXPECTED.items():
        path = ROWS / f'b002-run-{name}.jsonl'
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f'{path} hash mismatch: {actual_hash}')
        rows[name] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows[name]) != expected_count or len({row['id'] for row in rows[name]}) != expected_count:
            raise ValueError(f'{name}: wrong row count or duplicate IDs')
    ids_a = {row['id'] for row in rows['a']}
    if not {row['id'] for row in rows['b']} <= ids_a:
        raise ValueError('Run B has IDs absent from Run A')
    held_out = set(sorted(ids_a, key=lambda x: hashlib.sha256(('halo-b002-split-v1:' + x).encode()).digest())[:100])
    features = datasets.Features({'id': datasets.Value('string'), 'category': datasets.Value('string'),
                                  'messages': datasets.Value('string'), 'tools': datasets.Value('string'),
                                  'audios': datasets.List(datasets.Value('binary'))})
    summary = {'source_sha256': {name: value[0] for name, value in EXPECTED.items()}, 'split': 'sha256 halo-b002-split-v1; 100 A IDs held out', 'runs': {}}
    for name in ('a', 'b'):
        subsets = {}
        for split in ('train', 'test'):
            selected = [row for row in rows[name] if (row['id'] in held_out) == (split == 'test')]
            def generate(selected=selected):
                for row in selected:
                    messages = row['messages']
                    if messages[0]['role'] != 'system' or not isinstance(messages[0]['content'], list):
                        raise ValueError(f"{row['id']}: system content is not the required list")
                    audio = [Path(item['path']).read_bytes() for item in row['audios']]
                    yield {'id': row['id'], 'category': row['category'], 'messages': json.dumps(messages, ensure_ascii=False),
                           'tools': json.dumps(row['tools'], ensure_ascii=False), 'audios': audio}
            subsets[split] = datasets.Dataset.from_generator(generate, features=features, keep_in_memory=False)
        path = DEST / f'run-{name}'
        if path.exists():
            raise FileExistsError(f'{path} already exists; refusing to overwrite')
        datasets.DatasetDict(subsets).save_to_disk(str(path))
        check = datasets.load_from_disk(str(path))
        summary['runs'][name] = {'path': str(path), 'train': len(check['train']), 'test': len(check['test'])}
    (DEST / 'assembly-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    volume.commit()
    return summary


@app.function(volumes={'/mnt/halo': volume}, gpu='H100', timeout=1800)
def smoke():
    import os  # noqa: PLC0415
    import runpy  # noqa: PLC0415
    import sys  # noqa: PLC0415

    import datasets  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    sys.path.insert(0, '/work')
    from halo.data.collators.vlm import VLMDataCollator  # noqa: PLC0415

    os.chdir('/work')
    ds = datasets.load_from_disk(str(DEST / 'run-a'))
    candidate = None
    for i, row in enumerate(ds['train']):
        messages = json.loads(row['messages'])
        if (messages[-1]['role'] == 'assistant' and isinstance(messages[-1].get('content'), str)
                and messages[-2]['role'] == 'tool'
                and any(m['role'] == 'assistant' and m.get('tool_calls') for m in messages)):
            candidate = (i, messages)
            break
    if candidate is None:
        raise ValueError('No row with a call, tool result and closing assistant sentence')
    idx, messages = candidate
    import uuid  # noqa: PLC0415

    output = ROOT / 'final/b002' / f'g2-assemble-smoke-{uuid.uuid4().hex[:8]}'
    output.mkdir(parents=True)
    datasets.DatasetDict({'train': ds['train'].select([idx]), 'test': ds['test'].select([0])}).save_to_disk(str(output / 'fixture'))
    config = yaml.safe_load(Path('competition/project/configs/e2b-tool-calling-audio-pilot.yaml').read_text())
    config.update({'dataset': [str(output / 'fixture')], 'output_dir': str(output / 'training'), 'max_steps': 1,
                   'warmup_steps': 0, 'gradient_accumulation_steps': 1, 'eval_strategy': 'no',
                   'save_strategy': 'no', 'logging_steps': 1, 'dataloader_num_workers': 0, 'report_to': 'none'})
    config_path = output / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    original = VLMDataCollator.__call__
    captured = {}

    def capture(self, examples):
        batch = original(self, examples)
        if not captured:
            ids = batch['input_ids'][0].tolist()
            labels = batch['labels'][0].tolist()
            rendered = self.tokenizer.decode(ids, skip_special_tokens=False)
            trained = self.tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label != -100], skip_special_tokens=False)
            opener = self.tokenizer.convert_tokens_to_ids('<|tool_response>')
            closer = self.tokenizer.convert_tokens_to_ids('<tool_response|>')
            blocks = []
            for start, token in enumerate(ids):
                if token == opener:
                    end = next((i for i in range(start + 1, len(ids)) if ids[i] == closer), None)
                    if end is None:
                        raise ValueError('Unclosed Gemma tool-response block')
                    blocks.append((start, end))
            checks = {'call_trained': '<|tool_call>call:' in trained,
                      'closing_trained': messages[-1]['content'] in trained,
                      'tool_result_masked': bool(blocks) and all(
                          labels[i] == -100 for start, end in blocks for i in range(start + 1, end + 1))}
            evidence = {'row_id': ds['train'][idx]['id'], 'checks': checks, 'rendered': rendered, 'trained_spans': trained}
            (output / 'loss-evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n')
            print(json.dumps(evidence, indent=2, ensure_ascii=False), flush=True)  # noqa: T201
            captured.update(checks)
            if not all(checks.values()):
                raise RuntimeError(f'Loss span checks failed: {checks}')
        return batch

    VLMDataCollator.__call__ = capture
    try:
        sys.argv = ['scripts/training/sft.py', str(config_path)]
        runpy.run_path('scripts/training/sft.py', run_name='__main__')
        if not captured:
            raise RuntimeError('Training did not call VLMDataCollator')
        (DEST / 'loss-evidence.json').write_text((output / 'loss-evidence.json').read_text())
        return captured
    finally:
        VLMDataCollator.__call__ = original
        volume.commit()


@app.function(volumes={'/mnt/halo': volume}, secrets=[modal.Secret.from_name('huggingface')],
              cpu=4, memory=16384, timeout=7200)
def publish():
    import datasets  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    repo = 'ArthurCRodrigues/halo-spoken-tool-calls'
    api = HfApi()
    if not api.repo_info(repo, repo_type='dataset').private:
        raise ValueError(f'{repo} is not private')
    evidence = DEST / 'loss-evidence.json'
    if not evidence.exists() or not all(json.loads(evidence.read_text())['checks'].values()):
        raise ValueError('The trained loss-span evidence is missing or failed')
    result = {}
    for name in ('a', 'b'):
        dataset = datasets.load_from_disk(str(DEST / f'run-{name}'))
        dataset.push_to_hub(repo, config_name=f'b002-run-{name}', private=True)
        result[name] = {'train': len(dataset['train']), 'test': len(dataset['test'])}
    volume.commit()
    return {'repo': repo, 'configs': result}


@app.function(volumes={'/mnt/halo': volume}, secrets=[modal.Secret.from_name('huggingface')], timeout=600)
def verify_hub():
    import datasets  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    repo = 'ArthurCRodrigues/halo-spoken-tool-calls'
    api = HfApi()
    info = api.repo_info(repo, repo_type='dataset')
    if not info.private:
        raise ValueError('Dataset repository must remain private')
    result = {'revision': info.sha, 'private': info.private, 'splits': {}}
    for name in ('a', 'b'):
        local = datasets.load_from_disk(str(DEST / f'run-{name}'))
        for split in ('train', 'test'):
            remote = datasets.load_dataset(repo, name=f'b002-run-{name}', split=split, streaming=True)
            first = next(iter(remote))
            expected = local[split][0]
            if first != expected:
                raise ValueError(f'Hub {name}/{split} first row differs from the assembled dataset')
            result['splits'][f'{name}/{split}'] = {'first_id': first['id'], 'local_count': len(local[split])}
    (DEST / 'hub-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    volume.commit()
    return result


@app.function(timeout=120)
def lint():
    import subprocess  # noqa: PLC0415

    subprocess.run(['ruff', 'check', 'competition/tools/modal_assemble_final.py',
                    'competition/tools/modal_b002_serve.py'], cwd='/work', check=True)


@app.local_entrypoint()
def main():
    print(json.dumps(assemble.remote(), indent=2))  # noqa: T201

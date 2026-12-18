#!/usr/bin/env python3
"""Download a pinned official Grounding DINO checkpoint for local inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from urllib.parse import urlparse
from pathlib import Path

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MODEL_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / 'assets' / 'models' / 'grounding-dino-tiny'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_direct_cdn(directory):
    """Use the official resolved asset over direct TLS, verifying pinned SHA.

    Some workstation proxies support the HF metadata host but fail the CDN
    handshake. This optional path changes no shared proxy or TLS verification.
    Signed redirect URLs are kept in memory and never logged or persisted.
    """
    import httpx
    destination = directory/'model.safetensors'
    if destination.is_file() and sha256_file(destination) == MODEL_SHA256:
        return
    temporary = directory/'model.safetensors.partial'
    source = f'https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/model.safetensors'
    with httpx.Client(follow_redirects=False, timeout=30.) as client:
        response = client.head(source)
        if response.status_code >= 400:
            response.raise_for_status()
        redirect = response.headers.get('location')
    if not redirect or urlparse(redirect).hostname not in {
            'us.aws.cdn.hf.co', 'cas-bridge.xethub.hf.co', 'cdn-lfs.huggingface.co'}:
        raise RuntimeError('Official HF model did not resolve to an approved asset CDN')
    offset = temporary.stat().st_size if temporary.exists() else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    timeout = httpx.Timeout(120., connect=30.)
    with httpx.Client(follow_redirects=True, trust_env=False, timeout=timeout) as client:
        with client.stream('GET', redirect, headers=headers) as result:
            result.raise_for_status()
            if offset and result.status_code == 206:
                if not result.headers.get('content-range', '').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Asset CDN resume range does not match the partial checkpoint')
                mode = 'ab'
            else:
                offset, mode = 0, 'wb'
            received, announced = offset, offset
            with temporary.open(mode) as stream:
                for chunk in result.iter_bytes(chunk_size=1024*1024):
                    stream.write(chunk)
                    received += len(chunk)
                    if received-announced >= 32*1024*1024:
                        print(f'Official model download: {received/1024**2:.0f} MiB', flush=True)
                        announced = received
    if sha256_file(temporary) != MODEL_SHA256:
        raise RuntimeError('Downloaded checkpoint differs from official pinned HF SHA256; partial file retained')
    temporary.replace(destination)


def prepare(directory=DEFAULT_DIRECTORY, *, direct_cdn=False):
    from huggingface_hub import snapshot_download
    started = time.monotonic()
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=directory,
        allow_patterns=['*.json', '*.txt'] + ([] if direct_cdn else ['model.safetensors']), max_workers=4)
    if direct_cdn:
        download_direct_cdn(directory)
    required = ['config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'tokenizer.json', 'vocab.txt', 'model.safetensors']
    missing = [name for name in required if not (directory/name).is_file()]
    if missing:
        raise RuntimeError('Grounding DINO download incomplete: '+', '.join(missing))
    files = {name: {'bytes': (directory/name).stat().st_size, 'sha256': sha256_file(directory/name)}
             for name in required}
    if files['model.safetensors']['sha256'] != MODEL_SHA256:
        raise RuntimeError('Downloaded model SHA256 differs from the official pinned HF LFS object')
    report = {'status': 'prepared', 'model_id': MODEL_ID, 'revision': MODEL_REVISION,
        'local_model_directory': str(directory), 'files': files,
        'download_and_hash_wall_seconds': round(time.monotonic()-started, 3),
        'official_documentation': 'https://huggingface.co/docs/transformers/model_doc/grounding-dino',
        'scope': 'pretrained_local_image_detector_not_task_success_or_geometric_execution_certificate'}
    (directory/'preparation_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument('--direct-cdn', action='store_true', help='Bypass proxy only for the official weight CDN; verify pinned SHA256')
    args = parser.parse_args(argv)
    report = prepare(args.output, direct_cdn=args.direct_cdn)
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

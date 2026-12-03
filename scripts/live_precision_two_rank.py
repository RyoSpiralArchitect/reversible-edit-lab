"""Two Gloo ranks publish one rollback atomically on a shared local filesystem.

Each rank owns a row shard from every changed layer. The saved GPU inverse
prediction supplies the device arithmetic. Original state is used only by the
fixture loader for checks and expected digests. Workers only receive edited
shards, checked predictions and the sharded XOR from the serial GPU receipt.
The failure model is a worker process exit on a live, single-host filesystem.
"""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import hashlib
import json
import platform
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
from reversible_edit.codecs import decompress
from reversible_edit.roundoff import RoundoffPatch, make_roundoff_patch, storage_bit_digest


RANKS = range(2)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bytes_for(values, precision):
    """Little-endian logical storage words, including signed zeros."""
    floats = np.ascontiguousarray(values, dtype='<f4')
    if precision == 'float32':
        return floats.tobytes()
    if precision == 'bfloat16':
        words = floats.view('<u4')
        if np.any(words & 0xffff):
            raise ValueError('Unsupported non-BF16 input')
        return (words >> 16).astype('<u2').tobytes()
    raise ValueError(f'Unsupported precision {precision}')


def to_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def install(root, name, raw, *, replace=False):
    """Fully materialize a file before exposing its final path."""
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        path = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if replace:
            os.replace(path, root / name)
        else:
            try:
                os.link(path, root / name)
            except FileExistsError:
                if (root / name).read_bytes() != raw:
                    raise ValueError('Conflicting immutable shard')
    finally:
        path.unlink(missing_ok=True)


def visible(root):
    """A reader snapshots the pointer once and resolves only immutable blobs."""
    state = json.loads((root / 'current.json').read_bytes())
    hashes = state['shards']
    if len(hashes) != 2:
        raise ValueError('Incomplete manifest')
    for key in hashes:
        if digest((root / key).read_bytes()) != key:
            raise ValueError('Bad shard')
    return state


def make_shards(fixtures, root):
    shards = [{name: bytearray() for name in ['edited', 'predicted', 'xor', 'expected']} for _ in RANKS]
    evidence = []
    for file in fixtures:
        with np.load(file, allow_pickle=False) as record:
            patch_bytes = record['patch'].tobytes()
            patch = RoundoffPatch.from_bytes(patch_bytes)
            predicted, original, edited = (record[key] for key in ['predicted', 'original', 'edited'])
            if any(x.shape != patch.shape or x.dtype != np.float32 for x in [original, edited, predicted]):
                raise ValueError('Expected matching expanded FP32 arrays')
            if storage_bit_digest(predicted, patch.precision) != patch.predicted_digest or storage_bit_digest(original, patch.precision) != patch.target_digest:
                raise ValueError('Serial reference disagrees with receipt')
            serial = {name: bytes_for(x, patch.precision) for name, x in [('edited', edited), ('predicted', predicted), ('expected', original)]}
            nbytes = len(serial['predicted'])
            if patch.encoding == 'identity':
                serial['xor'] = bytes(nbytes)
            elif patch.exact and patch.encoding.startswith('xor_'):
                serial['xor'] = decompress(patch.payload, patch.encoding[4:], nbytes)
            else:
                raise ValueError('Expected an exact dense XOR correction')
            row_split = patch.shape[0] // 2
            if not 0 < row_split < patch.shape[0]:
                raise ValueError('At least two rows required')
            cut = (nbytes // patch.shape[0]) * row_split
            for rank, (start, end) in enumerate([(0, cut), (cut, nbytes)]):
                for name, blob in serial.items():
                    shards[rank][name].extend(blob[start:end])
            evidence.append({'file': file.name, 'sha256': digest(file.read_bytes()), 'receipt_sha256': digest(patch_bytes), 'shape': patch.shape, 'precision': patch.precision, 'row_split': row_split, 'start_sha256': digest(serial['edited']), 'target_sha256': digest(serial['expected']), 'factor_digests': {k: digest(record[k].tobytes()) for k in ['left','right'] if k in record}})
    source_hashes, target_hashes, records = [], [], []
    for rank, parts in enumerate(shards):
        src, tgt = (digest(parts[k]) for k in ['edited', 'expected'])
        install(root, src, parts['edited'])
        # The serialized split record excludes original bytes. Its hash binds the
        # input shard, split prediction, and correction to the transaction.
        data = parts['predicted'] + parts['xor']
        key = digest(data)
        install(root, key, data)
        source_hashes.append(src)
        target_hashes.append(tgt)
        records.append(key)
    source = {'generation': 0, 'shards': source_hashes, 'last_tx': None}
    txid = digest(to_json({'source': source, 'target': target_hashes, 'records': records, 'fixtures': evidence}))
    target = {'generation': 1, 'shards': target_hashes, 'last_tx': txid}
    tx = {'source': source, 'target': target, 'records': records}
    install(root, 'transaction.json', to_json(tx))
    install(root, 'current.json', to_json(source))
    return evidence, tx


class Stale(Exception):
    pass


@contextmanager
def commit_lock(root):
    with (root / 'publish.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def worker(root, rank, mode, rendezvous):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous.as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=10))
    try:
        transaction = json.loads((root / 'transaction.json').read_bytes())
        source, target = transaction['source'], transaction['target']
        if mode == 'stale':
            # Same expected source, a different operation. Receipt reuse after
            # publication must be rejected even when the target bits coincide.
            target = dict(target, last_tx='stale-other-transaction')
        snapshot = visible(root)
        if snapshot == target:
            return 0
        if snapshot != source:
            raise Stale('Expected predecessor no longer active')
        src = (root / source['shards'][rank]).read_bytes()
        record_key = transaction['records'][rank]
        data = (root / record_key).read_bytes()
        if digest(data) != record_key or len(data) != 2 * len(src):
            raise ValueError('Invalid split receipt')
        predictor, correction = np.frombuffer(data, dtype=np.uint8).reshape(2, len(src))
        result = np.bitwise_xor(predictor, correction).tobytes()
        if digest(result) != target['shards'][rank]:
            raise ValueError('Wrong restored shard')
        if rank == 0:
            install(root, target['shards'][rank], result)
        dist.barrier()
        if rank == 1:
            if mode == 'partial':
                os._exit(81)  # zero ack, second shard never installed
            install(root, target['shards'][rank], result)
        dist.barrier()
        if rank == 0:
            with commit_lock(root):
                current = visible(root)
                if current != source and current != target:
                    raise Stale('Concurrent commit')
                for key in target['shards']:
                    if digest((root / key).read_bytes()) != key:
                        raise ValueError('Commit lacks prepared shard')
                if current == source:
                    install(root, 'current.json', to_json(target), replace=True)
            if mode == 'committed':
                os._exit(82)  # visible, acknowledgment lost
        dist.barrier()
        return 0
    except Stale:
        return 83
    finally:
        dist.destroy_process_group()


def run_workers(root, mode, valid):
    rendezvous = root / f'gloo-{uuid.uuid4().hex}'
    procs, seen = [], []
    try:
        for rank in RANKS:
            log = root / f'{mode}-{rank}.log'
            with log.open('xb') as stdout:
                cmd = [sys.executable, '-I', __file__, '--worker', str(rank), '--store', str(root), '--mode', mode, '--rendezvous', str(rendezvous)]
                procs.append(subprocess.Popen(cmd, stdout=stdout, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 60
        while True:
            snap = visible(root)
            if snap not in valid:
                raise AssertionError('Reader observed an unexpected generation')
            if not seen or seen[-1] != snap['generation']:
                seen.append(snap['generation'])
            if all(proc.poll() is not None for proc in procs):
                break
            if time.monotonic() > deadline:
                raise TimeoutError('Worker timed out')
            time.sleep(.08)
        return {'mode': mode, 'exit_codes': [p.returncode for p in procs], 'reader_generations': seen}
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def check(fixtures, root):
    root.mkdir(parents=True, exist_ok=False)
    evidence, tx = make_shards(fixtures, root)
    src, tgt = tx['source'], tx['target']
    if any(a == b for a,b in zip(src['shards'], tgt['shards'], strict=True)):
        raise ValueError('Both changed shards must be distinguishable')
    outcomes = []
    for mode, expected, valid in [('partial', src, [src]), ('committed', tgt, [src,tgt]), ('retry', tgt, [tgt]), ('stale', tgt, [tgt])]:
        receipt = run_workers(root, mode, valid)
        codes = receipt['exit_codes']
        passed = {'partial': codes[0] != 0 and codes[1] == 81, 'committed': codes[0] == 82 and codes[1] != 0, 'retry': codes == [0,0], 'stale': codes == [83,83]}[mode]
        if mode == 'partial':
            # A reader could encounter one prepared shard on disk at this point.
            passed = passed and (root / tgt['shards'][0]).is_file() and not (root / tgt['shards'][1]).exists()
        receipt['post_state'] = visible(root)
        receipt['passed'] = passed and receipt['post_state'] == expected
        outcomes.append(receipt)
        if not receipt['passed']:
            raise RuntimeError(f'{mode} failed: {receipt}')
    return {'scope': 'single host CPU Gloo, two processes, shared POSIX storage, GPU predictor supplied by fixture, one publication coordinator', 'fixtures': evidence, 'initial': src, 'target': tgt, 'cases': outcomes, 'passed': True}


def synthetic(path):
    rng = np.random.default_rng(31415)
    original = rng.normal(size=(31,8)).astype(np.float32)
    edited = original + np.float32(.45)
    predicted = edited - np.float32(.45)
    patch = make_roundoff_patch(original, predicted, 'float32')
    np.savez(path, original=original, edited=edited, predicted=predicted, patch=np.frombuffer(patch.to_bytes(), dtype=np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial-row', type=Path, help='Measured GPU A-edit row.json and its sibling work/ fixtures')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--worker', type=int, choices=RANKS)
    parser.add_argument('--mode', choices=['partial','committed','retry','stale'])
    parser.add_argument('--rendezvous', type=Path)
    args = parser.parse_args()
    if args.worker is not None:
        return worker(args.store, args.worker, args.mode, args.rendezvous)
    if not args.out or args.out.exists() or bool(args.serial_row) == args.synthetic:
        parser.error('New --out and either --serial-row or --synthetic required')
    if args.synthetic:
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / 'synthetic.npz'
            synthetic(file)
            result = check([file], args.store.resolve())
        result['input_type'] = 'synthetic engineering smoke'
    else:
        row = json.loads(args.serial_row.read_bytes())
        fixture_dir = args.serial_row.parent.parent / 'work' / args.serial_row.parent.name
        fixtures = []
        for name, metadata in sorted(row['receipts'].items()):
            file = fixture_dir / f'{name}-fixture.npz'
            record = fixture_dir / f'{name}-record.npz'
            if digest(file.read_bytes()) != metadata['fixture_sha256'] or digest(record.read_bytes()) != metadata['sha256']:
                raise ValueError('Input hash differs from serial run')
            with np.load(file, allow_pickle=False) as data, np.load(record, allow_pickle=False) as receipt:
                for field in ['left', 'right', 'patch']:
                    if any((data[field].shape != receipt[field].shape,
                            data[field].dtype != receipt[field].dtype,
                            data[field].tobytes() != receipt[field].tobytes())):
                        raise ValueError(f'Serial record mismatch in {field}')
                if storage_bit_digest(data['edited'], row['precision']) != str(receipt['edited_digest'].item()):
                    raise ValueError('Edited state differs from serialized input binding')
            fixtures.append(file)
        if not fixtures or not row['complete'] or not row['exact'] or not row['next_B']:
            raise ValueError('Incomplete serial restoration')
        result = check(fixtures, args.store.resolve())
        result.update(input_type='recorded live edit', serial_row_sha256=digest(args.serial_row.read_bytes()),
                      algorithm=row['algorithm'], precision=row['precision'], case=row['A'],
                      serial_quality=row['quality'], serial_receipts=row['receipts'])
    result.update(script_sha256=digest(Path(__file__).read_bytes()), torch=version('torch'),
                  numpy=np.__version__, python=sys.version, platform=platform.platform())
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

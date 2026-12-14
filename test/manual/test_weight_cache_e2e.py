"""E2E test for WeightCacheDaemon with real model loading.

Checks that all TP/PP daemons publish the same version and rank zero can
fetch and import its weights through the versioned IPC protocol.

Usage:
    # With a small model (single GPU):
    python test/manual/test_weight_cache_e2e.py --model-path /path/to/model --tp-size 1

    # With a large model (multi-GPU):
    python test/manual/test_weight_cache_e2e.py --model-path /path/to/model --tp-size 4

Requires GPUs and the model to be available on disk.
"""

import argparse
import multiprocessing as mp
import os
import socket
import sys
import time

import msgspec

from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _global_rank(tp_size, pp_rank, tp_rank):
    return tp_size * pp_rank + tp_rank


def _temp_path(tp_size, pp_rank, tp_rank, suffix):
    return f"/tmp/sglang_weight_cache_rank{_global_rank(tp_size, pp_rank, tp_rank)}{suffix}"


def run_single_daemon(
    model_path,
    gpu_id,
    tp_size,
    tp_rank,
    pp_size,
    pp_rank,
    dist_init_method,
    socket_path,
    ready_path,
    load_format,
    dtype,
    quantization,
    trust_remote_code,
):
    """Run a single daemon process for one (pp_rank, tp_rank)."""
    import traceback

    from sglang.srt.server_args import ServerArgs
    from sglang.srt.weight_cache.daemon import WeightCacheDaemon

    server_args = ServerArgs(
        model_path=model_path,
        tp_size=tp_size,
        pp_size=pp_size,
        dp_size=1,
        load_format=load_format,
        dtype=dtype,
        quantization=quantization,
        trust_remote_code=trust_remote_code,
    )
    daemon = WeightCacheDaemon(
        server_args=server_args,
        gpu_id=gpu_id,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        dist_init_method=dist_init_method,
    )
    daemon.socket_path = socket_path
    daemon.ready_path = ready_path

    try:
        daemon.load()
    except Exception as e:
        tb = traceback.format_exc()
        print(
            f"[Daemon gpu={gpu_id} pp_rank={pp_rank} tp_rank={tp_rank}] "
            f"LOAD ERROR: {e}\n{tb}",
            flush=True,
        )
        with open(ready_path, "w") as f:
            f.write(f"ERROR: {e}\n")
        return

    daemon.serve()


def check_snapshots(tp_size, pp_size):
    from sglang.srt.weight_cache.ipc_loader import _request
    from sglang.srt.weight_cache.transport import TORCH_IPC_BACKEND

    versions = set()
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            path = _temp_path(tp_size, pp_rank, tp_rank, ".sock")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(10)
                sock.connect(path)
                send_msg(sock, {"type": "query_config"})
                spec = msgspec.convert(recv_msg(sock)["config"], type=LoadSpec)
            assert (spec.pp_rank, spec.tp_rank) == (pp_rank, tp_rank)
            reply, _ = _request(path, spec=spec, transport=TORCH_IPC_BACKEND)
            manifest = msgspec.msgpack.decode(reply["manifest"], type=SnapshotManifest)
            assert manifest.spec_digest == spec.digest()
            assert manifest.version and "entries" not in reply
            versions.add(manifest.version)
            if pp_rank == tp_rank == 0:
                rank_zero = path, spec, manifest

    assert len(versions) == 1, f"Daemons disagree on snapshot version: {versions}"
    path, spec, manifest = rank_zero
    tic = time.perf_counter()
    result, backend = _request(
        path, spec=spec, transport=TORCH_IPC_BACKEND, version=manifest.version
    )
    entries = result["entries"]
    assert entries and entries.keys() == manifest.storages.keys()
    print(
        f"Fetched {len(entries)} handles for snapshot {manifest.version} "
        f"in {time.perf_counter() - tic:.2f}s"
    )
    for name in list(entries)[:5]:
        tensor = backend.import_tensor(entries[name])
        assert tensor.nbytes == manifest.storages[name].nbytes
        print(
            f"  {name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"
        )

    try:
        _request(
            path,
            spec=msgspec.structs.replace(spec, tp_size=tp_size + 1),
            transport=TORCH_IPC_BACKEND,
        )
    except RuntimeError as exc:
        if "Daemon config mismatch" not in str(exc):
            raise
    else:
        raise AssertionError("Daemon accepted a different TP size")


def main():
    parser = argparse.ArgumentParser(description="E2E test for WeightCacheDaemon")
    parser.add_argument("--model-path", required=True, help="Path to model weights")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--load-format", default="auto", help="Weight load format")
    parser.add_argument("--dtype", default="auto", help="Model dtype")
    parser.add_argument("--quantization", default=None, help="Quantization method")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="Timeout in seconds")
    args = parser.parse_args()

    tp_size = args.tp_size
    pp_size = args.pp_size
    total_ranks = tp_size * pp_size
    print(f"=== E2E Test: WeightCacheDaemon TP={tp_size} PP={pp_size} ===")
    print(f"Model: {args.model_path}")

    dist_port = find_free_port()
    dist_init_method = f"tcp://127.0.0.1:{dist_port}"
    print(f"dist_init_method = {dist_init_method}")

    # Clean up old files
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            for suffix in [".sock", ".ready"]:
                p = _temp_path(tp_size, pp_rank, tp_rank, suffix)
                if os.path.exists(p):
                    os.unlink(p)

    mp.set_start_method("spawn", force=True)

    # Launch all daemon processes
    procs = []
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            gpu_id = pp_rank * tp_size + tp_rank
            sock_path = _temp_path(tp_size, pp_rank, tp_rank, ".sock")
            rdy_path = _temp_path(tp_size, pp_rank, tp_rank, ".ready")

            p = mp.Process(
                target=run_single_daemon,
                args=(
                    args.model_path,
                    gpu_id,
                    tp_size,
                    tp_rank,
                    pp_size,
                    pp_rank,
                    dist_init_method,
                    sock_path,
                    rdy_path,
                    args.load_format,
                    args.dtype,
                    args.quantization,
                    args.trust_remote_code,
                ),
                name=f"daemon_gpu{gpu_id}",
            )
            p.start()
            procs.append(p)
            print(
                f"Launched daemon gpu={gpu_id} pp_rank={pp_rank} "
                f"tp_rank={tp_rank} pid={p.pid}"
            )

    # Wait for all daemons to be ready
    print("Waiting for all daemons to load model...")
    start = time.time()
    error_found = False
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            ready_path = _temp_path(tp_size, pp_rank, tp_rank, ".ready")
            while not os.path.exists(ready_path):
                elapsed = time.time() - start
                if elapsed > args.timeout:
                    print(
                        f"ERROR: Daemon pp_rank={pp_rank} tp_rank={tp_rank} "
                        f"timeout after {args.timeout}s"
                    )
                    error_found = True
                    break
                for p in procs:
                    if not p.is_alive() and not os.path.exists(ready_path):
                        print(
                            f"ERROR: Daemon pid={p.pid} exited with code {p.exitcode}"
                        )
                        error_found = True
                        break
                if error_found:
                    break
                time.sleep(2)

            if error_found:
                break

            with open(ready_path) as f:
                content = f.read()
                if content.startswith("ERROR:"):
                    print(
                        f"ERROR: Daemon pp_rank={pp_rank} tp_rank={tp_rank} "
                        f"failed: {content.strip()}"
                    )
                    error_found = True
                    break

            print(
                f"Daemon pp_rank={pp_rank} tp_rank={tp_rank} ready "
                f"({time.time() - start:.0f}s)"
            )
        if error_found:
            break

    if error_found:
        for p in procs:
            if p.is_alive():
                p.terminate()
        sys.exit(1)

    print(
        f"\nAll {total_ranks} daemons ready! Total load time: {time.time() - start:.1f}s"
    )

    try:
        check_snapshots(tp_size, pp_size)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.kill()
                p.join()

    # Clean up
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            for suffix in [".sock", ".ready"]:
                path = _temp_path(tp_size, pp_rank, tp_rank, suffix)
                if os.path.exists(path):
                    os.unlink(path)

    print("\n=== E2E Test Passed! ===")


if __name__ == "__main__":
    main()

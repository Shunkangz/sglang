# SPDX-License-Identifier: Apache-2.0
"""Weight cache model loader — loads model weights from a Weight Cache Daemon.

Zero-copy mode: param.data points directly to transport-mapped GPU memory.
The daemon picks the backend (--weight-cache-transport) and names it in its
response. With torch_ipc the engine depends on the daemon staying alive; with
vmm_fd the engine's own mappings keep the weights valid.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import stat
import threading
import time
from typing import Optional

import msgspec
import torch
import torch.nn as nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform

from .config import snapshot_incompatibility
from .protocol import (
    PROTOCOL_VERSION,
    check_ipc_quant_support,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
)
from .schema import LoadSpec, SnapshotManifest
from .snapshot_loader import (
    Exported,
    Found,
    SnapshotLoader,
    WeightsOrigin,
    _local_device_uuid,
)
from .transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    WeightCacheTransportBackend,
    WeightTransport,
    check_hip_vmm_support,
    check_served_transport,
    get_client_transport_backend,
)
from .utils import daemon_alive

logger = logging.getLogger(__name__)


# How often the client polls the serving daemon's PID for liveness.
_DAEMON_LIVENESS_POLL_INTERVAL = 5.0


# This wire format carries the existing daemon's named tensors. It cannot
# describe arbitrary post-load Python state or attest to raw-load equivalence.
_IPC_FORMAT = b"ipc-tensors-v1"


def _request(
    socket_path: str, *, spec: LoadSpec, transport: str, version: Optional[str] = None
) -> Optional[tuple[dict, Optional[WeightCacheTransportBackend]]]:
    """Lookup only metadata, or transfer exactly the selected version.

    Only a missing socket is a miss. Refused connections, unsafe socket nodes,
    incompatible daemons and failed transfers must never trigger a disk load.
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(30)
        try:
            st = os.lstat(socket_path)
            if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
                raise RuntimeError(
                    f"Refusing to connect: {socket_path} is not a socket owned by this user."
                )
            sock.connect(socket_path)
        except FileNotFoundError:
            return None
        except ConnectionRefusedError as exc:
            raise RuntimeError(
                f"Daemon socket exists at {socket_path} but refused the connection."
            ) from exc

        announced = handshake_with_daemon(sock, expected_publication=version)
        config = msgspec.to_builtins(spec)
        send_msg(
            sock,
            {
                "type": "lookup" if version is None else "fetch_state",
                "protocol_version": PROTOCOL_VERSION,
                "config": config,
                "version": version,
            },
        )
        result = recv_msg(sock)
        status = result.get("status")
        if status not in ("ok", "mismatch"):
            raise RuntimeError(f"Daemon error: {result.get('message')}")
        remote = result["daemon_config" if status == "mismatch" else "config"]
        mismatches = load_spec_mismatches(remote, config)
        if status == "mismatch" or mismatches:
            raise RuntimeError(
                f"Daemon config mismatch, field: (daemon, engine): {mismatches}"
            )

        served = result["transport_backend"]
        check_served_transport(transport, served)
        if announced is not None and announced != served:
            raise RuntimeError(
                f"Weight cache daemon announced {announced!r} but served {served!r}."
            )
        if (
            announced is None
            and served == VMM_FD_BACKEND
            and not spec.quant_method
            and current_platform.is_rocm()
        ):
            raise RuntimeError(
                "HIP vmm_fd requires a daemon that advertises its transport "
                "to verify the unquantized weight layout. Upgrade the daemon."
            )
        check_hip_vmm_support(served, spec.quant_method)
        if version is None:
            return result, None

        backend = get_client_transport_backend(served)
        try:
            return backend.recv_fetch_state_response(sock, result), backend
        except BaseException:
            backend.close()
            raise


def _named_buffers(model: nn.Module):
    # Visit a shared module (e.g. one RoPE cache for every layer) only once,
    # but retain each name when a buffer is registered in multiple places.
    for prefix, module in model.named_modules():
        yield from module.named_buffers(
            prefix=prefix, recurse=False, remove_duplicate=False
        )


class _IpcTransport(WeightTransport):
    """Bridge the existing typed tensor backends to the snapshot lifecycle.

    Until load-diff lands each key identifies a named tensor, including its
    dtype and view, instead of an untyped backing allocation. The backend
    retains its existing alias handling. No handles travel in the manifest.
    """

    def __init__(self, *, backend=None, socket_path=None, spec=None):
        self.backend = backend
        self.socket_path = socket_path
        self.spec = spec
        self.entries = {}
        self.shuffled = []
        self.non_persistent = []
        self.small_m_w8a16 = {}
        self._preloaded_bytes = 0

    def export_model(
        self, model: nn.Module, *, preserve_aiter_shuffle: bool
    ) -> Exported:
        # state_dict includes ties and post-processing hooks, but omits
        # non-persistent buffers such as rotary embedding caches.
        tensors = {name: t.detach() for name, t in model.state_dict().items()}
        params = dict(model.named_parameters(remove_duplicate=False))
        buffers = {
            name: buf.detach()
            for name, buf in _named_buffers(model)
            if name not in tensors
        }
        tensors.update(buffers)
        self.non_persistent = list(buffers)
        # Block-FP8 post-processing sets this per linear layer. The forward
        # path reads it even on GPUs where the small-M kernel is disabled.
        self.small_m_w8a16 = {
            name: module.small_m_w8a16
            for name, module in model.named_modules()
            if hasattr(module, "small_m_w8a16")
        }
        if preserve_aiter_shuffle:
            self.shuffled = [
                name
                for name, param in params.items()
                if name.rsplit(".", 1)[-1] in ("w13_weight", "w2_weight")
                and getattr(param, "is_shuffled", False) is True
            ]
        return Exported(
            storages=tensors, shared=frozenset(params), load_diff=_IPC_FORMAT
        )

    def publish(self, *, storages, storages_meta):
        # Drop all aliases before VMM packing so it can free each original
        # allocation as it goes. The daemon has already dropped the model.
        state = {
            name: (tensor, storages_meta[name].sharing == "shared_ro")
            for name, tensor in storages.items()
        }
        storages.clear()
        self.entries = self.backend.prepare_export(state)
        return {
            "transport_backend": self.backend.name,
            "shuffled": self.shuffled,
            "non_persistent": self.non_persistent,
            "small_m_w8a16": self.small_m_w8a16,
        }

    def fetch(self, *, manifest, device):
        response = _request(
            self.socket_path,
            spec=self.spec,
            transport=manifest.source["transport_backend"],
            version=manifest.version,
        )
        if response is None:
            raise RuntimeError("Weight cache daemon disappeared after snapshot lookup")
        result, self.backend = response
        self._preloaded_bytes = result["preloaded_weights_bytes"]
        entries = result["entries"]
        if entries.keys() != manifest.storages.keys():
            raise RuntimeError("IPC tensor names changed after snapshot lookup")
        tensors = {}
        for name, entry in entries.items():
            meta = manifest.storages[name]
            tensor = self.backend.import_tensor(entry)
            if tensor.nbytes != meta.nbytes or tensor.device.type != meta.device:
                raise RuntimeError(f"IPC tensor {name} differs from its manifest")
            if entry["is_param"] != (meta.sharing == "shared_ro"):
                raise RuntimeError(f"IPC tensor {name} changed kind after lookup")
            tensors[name] = tensor
        return tensors

    @property
    def zero_copy(self):
        return True

    @property
    def preloaded_weights_bytes(self):
        return self._preloaded_bytes

    def close(self):
        if self.backend is not None:
            self.backend.close()


class WeightCacheModelLoader(SnapshotLoader):
    """Daemon publisher or engine reader of one immutable IPC snapshot.

    The daemon owns publication. Both client and engine-spawned daemon mode
    are readers. Only a client with no daemon on *any* rank may load raw.
    """

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        owner_backend: Optional[WeightCacheTransportBackend] = None,
        owner_sync=None,
    ):
        super().__init__(load_config, owner=owner_backend is not None)
        self.publisher = _IpcTransport(backend=owner_backend) if self._owner else None
        self._owner_sync = owner_sync
        self.socket_path = load_config.weight_cache_socket
        self.weight_cache_mode = load_config.weight_cache_mode
        self.spec: Optional[LoadSpec] = None
        self._manifest: Optional[SnapshotManifest] = None
        self._daemon_pid: Optional[int] = None

    def _sync(self, *, group, message, close_on_error=True):
        # The daemon's world group uses --weight-cache-timeout and exits
        # immediately on a failed collective to avoid hanging in teardown.
        if self._owner and self._owner_sync is not None:
            return self._owner_sync(message)
        return super()._sync(
            group=group, message=message, close_on_error=close_on_error
        )

    def _snapshot_support(self, *, spec, model_config, device_config):
        # Keep the existing IPC gates while generic snapshot support records
        # and validator attestations are unavailable.
        if reason := snapshot_incompatibility(spec):
            raise ValueError(reason)
        self.spec = spec
        if self._owner:
            return None
        method, config = resolve_cache_quantization(model_config)
        check_ipc_quant_support(method, config, where="client")
        self.socket_path = self.load_config.weight_cache_socket or get_socket_path(
            _local_device_uuid(device_config)
        )
        # A daemon serves just one immutable version. Read each local marker
        # together with its manifest so presence participates in PreLoadAgree.
        # A partial miss must stop all ranks before anyone allocates raw weights.
        lookup = _request(
            self.socket_path,
            spec=spec,
            transport=self.load_config.weight_cache_transport,
        )
        if lookup is None:
            if self.weight_cache_mode == "daemon":
                raise RuntimeError(
                    f"Weight cache daemon not available at {self.socket_path}. "
                    "In daemon mode, fallback to disk loading is disabled."
                )
            return "daemon absent"
        reply, _ = lookup
        self._daemon_pid = reply["pid"]
        self._manifest = msgspec.msgpack.decode(
            reply["manifest"], type=SnapshotManifest
        )
        if self._manifest.source["transport_backend"] != reply["transport_backend"]:
            raise RuntimeError("IPC manifest and daemon transport disagree")
        return None

    def _read_marker(self, *, group_tag):
        return None if self._owner else self._manifest.version

    def _find(self, *, tag, version, device_config):
        # SnapshotLoader verifies both the leader's version and this shard's
        # digest before the constructor runs. Reject cross-device mappings.
        local_uuid = _local_device_uuid(device_config)
        for meta in self._manifest.storages.values():
            if meta.device != "cpu" and meta.device_uuid != local_uuid:
                raise RuntimeError("IPC snapshot belongs to a different GPU")
        return Found(
            self._manifest, _IpcTransport(socket_path=self.socket_path, spec=self.spec)
        )

    def _lookup_agree_extra(self, *, spec, manifest):
        return msgspec.msgpack.encode(
            (self.weight_cache_mode, manifest.source["transport_backend"])
        )

    def _load_for_publish(self, *, loader, model_config, device_config, spec, raw_only):
        # The daemon also supports checkpoint loaders such as RunAI which
        # expose load_model only. Keep their normal post-processing exactly once.
        model = loader.load_model(
            model_config=model_config, device_config=device_config
        )
        try:
            exported = self.publisher.export_model(
                model,
                preserve_aiter_shuffle=(
                    self.publisher.backend.name == VMM_FD_BACKEND
                    and current_platform.is_rocm()
                    and not spec.quant_method
                ),
            )
        except Exception as exc:
            # Report a local export failure at the publication vote. Exceptions
            # from the raw loader above must propagate immediately.
            logger.exception("IPC snapshot export failed")
            exported = Exported(storages={}, error=repr(exc))
        return model, exported

    def _make_transport(self):
        return self.publisher

    def _stage(self, *, tag, manifest):
        self._manifest = manifest

    def _announce(self, *, group_tag, version):
        # The daemon opens its socket only after publish_snapshot returns
        # successfully on every rank and the cluster readiness barrier passes.
        pass

    def _discard(self, *, tag, group_tag, version):
        self._manifest = None

    def _check_format(self, manifest):
        if manifest.load_diff != _IPC_FORMAT or manifest.attestation:
            raise ValueError("Unsupported IPC snapshot format")

    def _prepare_install(self, *, skeleton, manifest, spec):
        refs = dict(skeleton.named_parameters(remove_duplicate=False))
        refs.update(_named_buffers(skeleton))
        missing = [
            name
            for name, t in refs.items()
            if t.is_meta and name not in manifest.storages
        ]
        if missing:
            raise RuntimeError(f"Missing IPC tensors for meta model: {missing[:10]}")
        return refs

    def _install_snapshot(self, *, skeleton, manifest, storages, spec, constructed):
        shuffled = set(manifest.source["shuffled"])
        non_persistent = set(manifest.source["non_persistent"])
        private = {}
        for name, tensor in storages.items():
            ref = constructed.get(name)
            if ref is not None and (
                tensor.shape != ref.shape or tensor.dtype != ref.dtype
            ):
                raise RuntimeError(
                    f"IPC shape/dtype mismatch for {name}: {tensor.shape}/{tensor.dtype} "
                    f"vs model={ref.shape}/{ref.dtype}"
                )
            # Only clone after the base loader pins the mappings. An async
            # buffer copy can then finish even if a subsequent install fails.
            is_param = manifest.storages[name].sharing == "shared_ro"
            if not is_param:
                # Preserve views into one buffer while isolating its writes
                # from the daemon and other readers.
                storage = tensor.untyped_storage()
                if storage not in private:
                    private[storage] = storage.clone()
                tensor = torch.empty(0, device=tensor.device, dtype=tensor.dtype).set_(
                    private[storage],
                    tensor.storage_offset(),
                    tensor.size(),
                    tensor.stride(),
                )
            self._set_module_tensor(
                skeleton,
                name,
                tensor,
                is_param=is_param,
                aiter_shuffled=name in shuffled,
                persistent=name not in non_persistent,
            )

        # Restore dispatch flags and views without reprocessing shared weights.
        for path, enabled in manifest.source["small_m_w8a16"].items():
            skeleton.get_submodule(path).small_m_w8a16 = enabled
        self._rebuild_stale_views(skeleton)
        return skeleton.eval()

    def load_model(self, *, model_config, device_config):
        self._manifest = None
        model = super().load_model(
            model_config=model_config, device_config=device_config
        )
        if self.origin is WeightsOrigin.SNAPSHOT:
            transport = self._manifest.source["transport_backend"]
            self._start_daemon_liveness_watchdog(
                self._daemon_pid, fatal=transport == TORCH_IPC_BACKEND
            )
            logger.info(
                "[WeightCacheModelLoader] Loaded model via IPC snapshot version=%s "
                "(mode=%s, transport=%s)",
                self._manifest.version,
                self.weight_cache_mode,
                transport,
            )
        elif not self._owner:
            logger.warning(
                "No weight cache daemon at %s, loaded model from disk", self.socket_path
            )
        return model

    def download_model(self, model_config):
        """The daemon handles its own model downloading."""

    def _start_daemon_liveness_watchdog(
        self, daemon_pid: Optional[int], *, fatal: bool = True
    ) -> None:
        """Fail loud if the serving daemon dies while we hold its weights.

        With torch_ipc (``fatal=True``), in both client and (engine-spawned)
        daemon mode, the model's param.data points into the daemon's GPU memory
        via CUDA IPC, and CUDA graphs may capture those addresses. If the daemon
        exits, the pointers dangle:
        forward passes would read freed GPU memory -> illegal-address crashes or
        silent garbage. There is no safe in-place recovery, so a background
        thread polls the daemon PID and, on death, SIGKILLs this process with a
        clear message instead of letting it serve corrupt results.

        With ``fatal=False`` (vmm_fd, whose mappings keep the weights valid)
        the thread only logs that the daemon exited and stops.
        """
        if not daemon_pid or daemon_pid <= 0:
            logger.warning(
                "[WeightCacheModelLoader] Daemon did not report a PID; skipping the "
                "daemon-liveness watchdog. A daemon crash will not be detected."
            )
            return

        def _watch() -> None:
            while True:
                time.sleep(_DAEMON_LIVENESS_POLL_INTERVAL)
                if not daemon_alive(daemon_pid):
                    if not fatal:
                        logger.warning(
                            f"[WeightCacheModelLoader] Weight cache daemon "
                            f"(pid={daemon_pid}) exited. This engine's own VMM "
                            f"mappings keep its weights valid; serving continues."
                        )
                        return
                    logger.critical(
                        f"[WeightCacheModelLoader] Weight cache daemon "
                        f"(pid={daemon_pid}) died while this engine holds its "
                        f"weights via CUDA IPC. The mapped weight pointers are "
                        f"now dangling; continuing would read freed GPU memory. "
                        f"Terminating this process."
                    )
                    os.kill(os.getpid(), signal.SIGKILL)
                    return

        threading.Thread(
            target=_watch, name="weight-cache-daemon-watchdog", daemon=True
        ).start()
        logger.info(
            f"[WeightCacheModelLoader] Started daemon-liveness watchdog for "
            f"pid={daemon_pid}"
        )

    @staticmethod
    def _rebuild_stale_views(model):
        """Rebuild tensor views that went stale after IPC weight replacement.

        RadixLinearAttention.conv_weights is a view of conv1d.weight created
        during __init__. After IPC mapping replaces conv1d.weight with a new
        tensor, the old view still points to meta-device storage. Recreate
        it from the now-valid parameter.
        """
        try:
            from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
        except ImportError:
            return

        count = 0
        for _, module in model.named_modules():
            conv1d = getattr(module, "conv1d", None)
            attn = getattr(module, "attn", None)
            if conv1d is not None and isinstance(attn, RadixLinearAttention):
                if hasattr(conv1d, "weight") and conv1d.weight is not None:
                    attn.refresh_conv_weights(conv1d.weight)
                    if hasattr(conv1d, "bias") and conv1d.bias is not None:
                        attn.bias = conv1d.bias
                    count += 1

        if count > 0:
            logger.info(
                f"[WeightCacheModelLoader] Rebuilt {count} stale conv_weights views"
            )

    @staticmethod
    def _set_module_tensor(
        model, name, tensor, is_param=True, *, aiter_shuffled=False, persistent=True
    ):
        """Replace or register a parameter/buffer in the model by its full dotted name.

        This is necessary because setting param.data on a meta-device tensor
        raises a type mismatch error (meta and CUDA tensors have incompatible
        dispatch keys). Instead, we walk the module tree and use setattr to
        replace the entire parameter/buffer object.

        If the attribute already exists as a parameter/buffer, it is replaced.
        If it doesn't exist (e.g. post-quantization params like weight_scale),
        it is registered as a new parameter or buffer.
        """
        parts = name.split(".")
        obj = model
        for part in parts[:-1]:
            obj = getattr(obj, part)
        leaf_name = parts[-1]
        if is_param:
            # requires_grad=False: the memory is shared with the daemon and must
            # be treated as read-only, and SGLang is inference-only, so autograd
            # must never write into it.
            new_param = nn.Parameter(tensor, requires_grad=False)
            if aiter_shuffled:
                new_param.is_shuffled = True
            setattr(obj, leaf_name, new_param)
        else:
            # register_buffer raises KeyError if the name already exists as a
            # parameter or plain attribute (not a buffer). This happens when
            # process_weights_after_loading converts a parameter to a buffer
            # (e.g. Mamba's A_log). Remove the old attribute first.
            if leaf_name in obj._parameters:
                del obj._parameters[leaf_name]
            elif hasattr(obj, leaf_name) and leaf_name not in obj._buffers:
                delattr(obj, leaf_name)
            obj.register_buffer(leaf_name, tensor, persistent=persistent)

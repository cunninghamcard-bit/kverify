from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_build_id(
    kernel_name: str,
    source_sha256: Optional[str],
    ir_sha256: Optional[str],
    compiler: Optional[str],
    compile_options: Sequence[str],
    signature: Sequence[str],
    specialization_constants: Mapping[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "kernel_name": kernel_name,
            "source_sha256": source_sha256,
            "ir_sha256": ir_sha256,
            "compiler": compiler,
            "compile_options": list(compile_options),
            "signature": list(signature),
            "specialization_constants": dict(sorted(specialization_constants.items())),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "build_" + _sha256_bytes(canonical)[:24]


def _normalize_dtype_name(raw_dtype: Any) -> str:
    s = str(raw_dtype)
    if s.startswith("torch."):
        s = s[len("torch.") :]
    mapping = {
        "float16": "f16",
        "half": "f16",
        "bfloat16": "bf16",
        "float32": "f32",
        "float": "f32",
        "float64": "f64",
        "double": "f64",
        "int8": "i8",
        "uint8": "u8",
        "int16": "i16",
        "short": "i16",
        "uint16": "u16",
        "int32": "i32",
        "int": "i32",
        "uint32": "u32",
        "int64": "i64",
        "long": "i64",
        "uint64": "u64",
        "bool": "i1",
    }
    return mapping.get(s, s)


def _is_tensor_like(obj: Any) -> bool:
    return (
        hasattr(obj, "shape")
        and hasattr(obj, "dtype")
        and (hasattr(obj, "stride") or hasattr(obj, "strides"))
        and (hasattr(obj, "element_size") or hasattr(obj, "itemsize"))
    )


def inspect_tensor_arg(
    obj: Any,
    alias_registry: Dict[int, str],
    access: Optional[str] = None,
) -> Dict[str, Any]:
    dtype = _normalize_dtype_name(obj.dtype)
    elem_bytes = int(obj.element_size() if hasattr(obj, "element_size") else obj.itemsize)
    shape = [int(d) for d in obj.shape]
    if callable(getattr(obj, "stride", None)):
        strides = [int(s) for s in obj.stride()]
    else:
        raw_strides = getattr(obj, "strides")
        strides = [int(s) // elem_bytes for s in raw_strides]

    storage_offset = int(obj.storage_offset()) if callable(getattr(obj, "storage_offset", None)) else 0
    storage_ptr: Optional[int] = None
    total_storage_elems: Optional[int] = None

    if callable(getattr(obj, "untyped_storage", None)):
        st = obj.untyped_storage()
        storage_ptr = int(st.data_ptr())
        total_storage_elems = int(st.nbytes()) // elem_bytes
    elif callable(getattr(obj, "storage", None)):
        st = obj.storage()
        storage_ptr = int(st.data_ptr())
        total_storage_elems = int(st.size())
    elif callable(getattr(obj, "data_ptr", None)):
        base_ptr = int(obj.data_ptr()) - storage_offset * elem_bytes
        storage_ptr = base_ptr

    if total_storage_elems is None:
        if any(d == 0 for d in shape):
            total_storage_elems = 0
        else:
            max_idx = storage_offset
            for dim_sz, st_val in zip(shape, strides):
                if dim_sz > 1 and st_val > 0:
                    max_idx += (dim_sz - 1) * st_val
            total_storage_elems = max_idx + 1

    alias_group: Optional[str] = None
    if storage_ptr is not None and storage_ptr != 0:
        if storage_ptr not in alias_registry:
            alias_registry[storage_ptr] = f"storage_{len(alias_registry)}"
        alias_group = alias_registry[storage_ptr]

    return {
        "dtype": dtype,
        "elem_bytes": elem_bytes,
        "shape": shape,
        "strides": strides,
        "storage_offset_elems": storage_offset,
        "total_storage_elems": total_storage_elems,
        "alias_group": alias_group,
        "access": access,
    }


def inspect_scalar_arg(val: Any, explicit_dtype: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(val, bool):
        return {
            "dtype": explicit_dtype or "i1",
            "int_value": 1 if val else 0,
            "raw_bits_hex": "0x1" if val else "0x0",
        }
    if isinstance(val, int):
        dt = explicit_dtype or ("i32" if -(1 << 31) <= val <= (1 << 31) - 1 else "i64")
        mask = (1 << 32) - 1 if dt in ("i32", "u32") else (1 << 64) - 1
        width = 8 if dt in ("i32", "u32") else 16
        return {
            "dtype": dt,
            "int_value": int(val),
            "raw_bits_hex": f"0x{int(val) & mask:0{width}x}",
        }
    if isinstance(val, float):
        dt = explicit_dtype or "f32"
        if dt == "f64":
            bits64 = struct.unpack("<Q", struct.pack("<d", val))[0]
            return {
                "dtype": "f64",
                "int_value": None,
                "raw_bits_hex": f"0x{bits64:016x}",
            }
        bits32 = struct.unpack("<I", struct.pack("<f", val))[0]
        return {
            "dtype": "f32",
            "int_value": None,
            "raw_bits_hex": f"0x{bits32:08x}",
        }
    raise TypeError(f"Unsupported scalar kernel argument type: {type(val)!r}")


def _normalize_dim3(dim: Any, meta: Mapping[str, Any]) -> List[int]:
    if callable(dim):
        dim = dim(dict(meta))
    if isinstance(dim, int):
        return [int(dim), 1, 1]
    vals = [int(x) for x in dim]
    if len(vals) == 1:
        return [vals[0], 1, 1]
    if len(vals) == 2:
        return [vals[0], vals[1], 1]
    if len(vals) == 3:
        return vals
    raise ValueError(f"Invalid 3D launch dimension tuple: {dim!r}")


class LaunchTraceRecorder:
    def __init__(
        self,
        kernel_name: str,
        *,
        source_text: Optional[str] = None,
        ir_bytes: Optional[bytes] = None,
        compiler: Optional[str] = None,
        compile_options: Sequence[str] = (),
        signature: Sequence[str] = (),
        specialization_constants: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.kernel_name = kernel_name
        self.source_sha256 = _sha256_bytes(source_text.encode("utf-8")) if source_text is not None else None
        self.ir_sha256 = _sha256_bytes(ir_bytes) if ir_bytes is not None else None
        self.compiler = compiler
        self.compile_options = list(compile_options)
        self.signature = list(signature)
        self.specialization_constants: Dict[str, Any] = dict(specialization_constants or {})
        self.build_id = compute_build_id(
            self.kernel_name,
            self.source_sha256,
            self.ir_sha256,
            self.compiler,
            self.compile_options,
            self.signature,
            self.specialization_constants,
        )
        self.observed_launches: List[Dict[str, Any]] = []

    @classmethod
    def from_triton_kernel(
        cls,
        jit_fn: Any,
        *,
        ir_path: Optional[Path] = None,
        compiler: Optional[str] = None,
        compile_options: Sequence[str] = (),
        specialization_constants: Optional[Mapping[str, Any]] = None,
    ) -> "LaunchTraceRecorder":
        target_fn = getattr(jit_fn, "fn", jit_fn)
        kname = getattr(target_fn, "__name__", str(jit_fn))
        try:
            src_txt = inspect.getsource(target_fn)
        except OSError:
            src_txt = None
        param_names = list(getattr(jit_fn, "arg_names", ()))
        if not param_names and callable(target_fn):
            param_names = list(inspect.signature(target_fn).parameters.keys())
        ir_bytes = Path(ir_path).read_bytes() if ir_path is not None else None
        if compiler is None:
            try:
                triton = importlib.import_module("triton")
                compiler = f"triton-{getattr(triton, '__version__', 'unknown')}"
            except ImportError:
                compiler = None
        return cls(
            kname,
            source_text=src_txt,
            ir_bytes=ir_bytes,
            compiler=compiler,
            compile_options=compile_options,
            signature=param_names,
            specialization_constants=specialization_constants,
        )

    def record_call(
        self,
        *,
        grid: Any,
        block: Any = (1, 1, 1),
        args: Optional[Mapping[str, Any]] = None,
        tensor_access: Optional[Mapping[str, str]] = None,
        constexprs: Optional[Mapping[str, Any]] = None,
        dynamic_shared_mem_bytes: Optional[int] = None,
        tma_descriptors: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        meta = dict(self.specialization_constants)
        if constexprs:
            meta.update(constexprs)
        g3 = _normalize_dim3(grid, meta)
        b3 = _normalize_dim3(block, meta)
        alias_registry: Dict[int, str] = {}
        tensors: Dict[str, Any] = {}
        scalars: Dict[str, Any] = {}
        access_map = dict(tensor_access or {})

        for name, val in (args or {}).items():
            if name in self.specialization_constants or (constexprs and name in constexprs):
                continue
            if _is_tensor_like(val):
                tensors[name] = inspect_tensor_arg(val, alias_registry, access=access_map.get(name))
            elif val is not None:
                scalars[name] = inspect_scalar_arg(val)

        rec = {
            "build_id": self.build_id,
            "grid": g3,
            "block": b3,
            "dynamic_shared_mem_bytes": dynamic_shared_mem_bytes,
            "tensors": tensors,
            "scalars": scalars,
            "tma_descriptors": dict(tma_descriptors) if tma_descriptors else None,
        }
        self.observed_launches.append(rec)
        return rec

    def to_trace_dict(self) -> Dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "provenance": {
                "build_id": self.build_id,
                "source_sha256": self.source_sha256,
                "ir_sha256": self.ir_sha256,
                "compiler": self.compiler,
                "compile_options": self.compile_options,
                "signature": self.signature,
                "specialization_constants": self.specialization_constants,
            },
            "observed_launches": self.observed_launches,
        }

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), indent=2)


def bind_launch_trace_to_point_contract(
    trace: Mapping[str, Any] | str,
    *,
    launch_index: int = 0,
    kverify_bin: Optional[str | Path] = None,
) -> Dict[str, Any]:
    binary = str(kverify_bin) if kverify_bin is not None else (shutil.which("kverify") or "kverify")
    payload = trace if isinstance(trace, str) else json.dumps(trace, indent=2)
    with tempfile.NamedTemporaryFile("w", suffix=".trace.json", delete=False, encoding="utf-8") as tf:
        tf.write(payload)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [binary, "bind-launch", str(tmp_path), "--launch-index", str(launch_index)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"kverify bind-launch exited with {proc.returncode}")
        return json.loads(proc.stdout)
    finally:
        tmp_path.unlink(missing_ok=True)


def synthesize_candidate_contract(
    trace: Mapping[str, Any] | str,
    *,
    kverify_bin: Optional[str | Path] = None,
) -> Dict[str, Any]:
    binary = str(kverify_bin) if kverify_bin is not None else (shutil.which("kverify") or "kverify")
    payload = trace if isinstance(trace, str) else json.dumps(trace, indent=2)
    with tempfile.NamedTemporaryFile("w", suffix=".trace.json", delete=False, encoding="utf-8") as tf:
        tf.write(payload)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [binary, "synthesize-contract", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                proc.stderr.strip() or f"kverify synthesize-contract exited with {proc.returncode}"
            )
        return json.loads(proc.stdout)
    finally:
        tmp_path.unlink(missing_ok=True)

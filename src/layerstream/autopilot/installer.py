"""Transactional One-Click Install & `< 10 ms` One-Click Revert for verified X-Ray builds.

Safety Guarantees:
  1. NEVER mutates `/opt/homebrew/Cellar`, `/usr/bin`, or the user's git working tree in place.
  2. Unified canonical overlay root (`$XRAY_OPTIMIZED_ROOT` or `~/.local/xray-optimized/bin`).
  3. Validates `build_id` against path traversal, verifies candidate SHA-256, bundles relative `lib/`
     if present, checks dynamic library linkage (`otool -L` / `ldd`), and FAILS CLOSED on Apple Silicon
     if `codesign --force --sign -` or `codesign --verify --strict` fails (`B-5`).
  4. Refuses installation and auto-reverts shims (`STOCK_BINARY_UPGRADED`) whenever the stock binary
     was modified OR deleted (e.g. `brew upgrade` removing the old Cellar version, `H-3`).
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .flight_recorder import AutopilotLedger, file_sha256_fast

_VALID_BUILD_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def default_overlay_root() -> Path:
    return Path(
        os.environ.get("XRAY_OPTIMIZED_ROOT", Path.home() / ".local/xray-optimized")
    ).expanduser()


class OneClickInstaller:
    """Manage atomic installation, health checks, and instant rollback of optimized binaries."""

    def __init__(self, ledger: AutopilotLedger, overlay_root: str | Path | None = None) -> None:
        self.ledger = ledger
        self.overlay_root = Path(overlay_root).expanduser() if overlay_root is not None else default_overlay_root()
        self.bin_dir = self.overlay_root / "bin"
        self.store_dir = self.overlay_root / "store"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def path_export_snippet(self) -> str:
        return f'export PATH="{self.bin_dir}:$PATH"'

    def _validate_build_id(self, build_id: str) -> bool:
        if not _VALID_BUILD_ID_RE.fullmatch(build_id) or ".." in build_id:
            return False
        slot = (self.store_dir / build_id).resolve()
        return slot.parent == self.store_dir.resolve()

    def _is_stock_binary_stale(self, build: dict[str, Any]) -> tuple[bool, str]:
        stock_exe = Path(str(build["exe_path"]))
        expected_stock_sha = str(build.get("stock_sha256") or "")
        # `H-3`: If `brew upgrade` or `pacman -Syu` deleted the old versioned Cellar/stock path, it IS stale!
        if not stock_exe.is_file():
            return (
                True,
                f"Stock binary {stock_exe} no longer exists (likely removed by `brew upgrade` or `pacman -Syu`).",
            )
        if expected_stock_sha:
            live_stock_sha = file_sha256_fast(stock_exe)
            if not live_stock_sha or live_stock_sha != expected_stock_sha:
                return (
                    True,
                    f"Stock binary {stock_exe} was updated since this optimization was built.",
                )
        return False, ""

    def _verify_dynamic_linkage(self, bin_path: Path, slot_dir: Path) -> tuple[bool, str]:
        """Reject binaries with broken `@executable_path` / `$ORIGIN` / `not found` shared-library links (`H-7`)."""
        if platform.system() == "Darwin":
            otool = shutil.which("otool") or "/usr/bin/otool"
            if Path(otool).is_file():
                cp = subprocess.run([otool, "-L", str(bin_path)], capture_output=True, text=True, timeout=5)
                for ln in cp.stdout.splitlines()[1:]:
                    dep = ln.strip().split(" (", 1)[0].strip()
                    if dep.startswith("@executable_path/"):
                        rel = dep[len("@executable_path/") :]
                        if not (slot_dir / rel).exists():
                            return False, f"Missing bundled dylib for {dep}"
        elif shutil.which("ldd"):
            cp = subprocess.run(["ldd", str(bin_path)], capture_output=True, text=True, timeout=5)
            if "not found" in cp.stdout:
                return False, f"Unresolved shared library in ldd output: {cp.stdout[:240]}"
        return True, ""

    def install(self, build_id: str) -> dict[str, Any]:
        """Atomically install `build_id` into `<overlay_root>/bin/<bin_name>`."""
        if not self._validate_build_id(build_id):
            return {"ok": False, "error_code": "INVALID_BUILD_ID", "error": f"Invalid build_id {build_id!r}"}
        build = self.ledger.get_build(build_id)
        if build is None:
            return {"ok": False, "error_code": "BUILD_NOT_FOUND", "error": f"Unknown build_id {build_id!r}"}
        if not int(build.get("test_suite_passed") or 0):
            return {
                "ok": False,
                "error_code": "UNVERIFIED_BUILD",
                "error": "Refusing to install a build whose test suite or parity check did not pass.",
            }

        stale, stale_why = self._is_stock_binary_stale(build)
        if stale:
            return {"ok": False, "error_code": "STOCK_BINARY_UPGRADED", "error": stale_why}

        cand_src = Path(str(build["candidate_bin_path"]))
        if not cand_src.is_file():
            return {"ok": False, "error_code": "CANDIDATE_MISSING", "error": f"Built binary not found at {cand_src}"}

        actual_cand_sha = file_sha256_fast(cand_src)
        if actual_cand_sha != build["candidate_sha256"]:
            return {
                "ok": False,
                "error_code": "CANDIDATE_SHA_MISMATCH",
                "error": "Built candidate binary SHA-256 no longer matches the verified ABBA receipt.",
            }

        bin_name = Path(str(build["bin_name"])).name
        if not bin_name or "/" in bin_name or bin_name in (".", ".."):
            return {"ok": False, "error_code": "INVALID_BIN_NAME", "error": f"Invalid bin_name {bin_name!r}"}

        slot_dir = self.store_dir / build_id
        slot_dir.mkdir(parents=True, exist_ok=True)
        # Copy optional bundled `lib/` sibling directory if present (`H-7`)
        sib_lib = cand_src.parent / "lib"
        if sib_lib.is_dir() and not (slot_dir / "lib").exists():
            shutil.copytree(sib_lib, slot_dir / "lib", symlinks=True)

        stored_bin = slot_dir / bin_name
        tmp_copy = slot_dir / f".{bin_name}.tmp.{os.getpid()}"
        shutil.copy2(cand_src, tmp_copy)
        tmp_copy.chmod(0o755)

        # `B-5`: Fail-closed Apple Silicon `codesign --force --sign -` + `--verify --strict`
        codesigned = False
        if platform.system() == "Darwin":
            cs_bin = shutil.which("codesign") or "/usr/bin/codesign"
            if not Path(cs_bin).is_file():
                tmp_copy.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "error_code": "CODESIGN_MISSING",
                    "error": "macOS `codesign` tool missing; refusing unsigned arm64 binary install.",
                }
            cp_sign = subprocess.run(
                [cs_bin, "--force", "--sign", "-", str(tmp_copy)],
                capture_output=True, text=True, timeout=10,
            )
            cp_ver = (
                subprocess.run(
                    [cs_bin, "--verify", "--strict", str(tmp_copy)],
                    capture_output=True, text=True, timeout=10,
                )
                if cp_sign.returncode == 0
                else cp_sign
            )
            if cp_sign.returncode != 0 or cp_ver.returncode != 0:
                tmp_copy.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "error_code": "CODESIGN_FAILED",
                    "error": f"Apple Silicon codesign failed: {(cp_sign.stderr or cp_ver.stderr).strip()}",
                }
            codesigned = True

        link_ok, link_err = self._verify_dynamic_linkage(tmp_copy, slot_dir)
        if not link_ok:
            tmp_copy.unlink(missing_ok=True)
            return {"ok": False, "error_code": "BROKEN_DYNAMIC_LINKAGE", "error": link_err}

        os.replace(tmp_copy, stored_bin)
        if not os.access(stored_bin, os.X_OK):
            return {"ok": False, "error_code": "NOT_EXECUTABLE", "error": f"{stored_bin} is not executable"}

        symlink_dst = self.bin_dir / bin_name
        tmp_link = self.bin_dir / f".{bin_name}.ln.{os.getpid()}"
        tmp_link.unlink(missing_ok=True)
        os.symlink(stored_bin, tmp_link)
        os.replace(tmp_link, symlink_dst)

        for other in self.ledger.list_builds():
            if other["bin_name"] == bin_name and other["build_id"] != build_id and other["installed"]:
                self.ledger.set_build_installed(other["build_id"], installed=False, symlink_path="")
        self.ledger.set_build_installed(build_id, installed=True, symlink_path=str(symlink_dst))

        return {
            "ok": True,
            "build_id": build_id,
            "bin_name": bin_name,
            "installed_symlink": str(symlink_dst),
            "stored_binary": str(stored_bin),
            "stock_preserved_at": str(build["exe_path"]),
            "codesigned_macos": codesigned,
            "path_hint": self.path_export_snippet(),
        }

    def revert(self, build_id: str) -> dict[str, Any]:
        """Atomically remove the optimized symlink for `build_id` without clobbering newer active builds (`M-1`)."""
        if not self._validate_build_id(build_id):
            return {"ok": False, "error_code": "INVALID_BUILD_ID", "error": f"Invalid build_id {build_id!r}"}
        build = self.ledger.get_build(build_id)
        if build is None:
            return {"ok": False, "error_code": "BUILD_NOT_FOUND", "error": f"Unknown build_id {build_id!r}"}
        bin_name = Path(str(build["bin_name"])).name
        symlink_dst = self.bin_dir / bin_name
        expected_target = (self.store_dir / build_id / bin_name).resolve()
        if symlink_dst.is_symlink():
            try:
                cur_target = Path(os.readlink(symlink_dst))
                if not cur_target.is_absolute():
                    cur_target = (symlink_dst.parent / cur_target).resolve()
                else:
                    cur_target = cur_target.resolve()
                if cur_target == expected_target:
                    symlink_dst.unlink(missing_ok=True)
            except OSError:
                symlink_dst.unlink(missing_ok=True)
        self.ledger.set_build_installed(build_id, installed=False, symlink_path="")
        return {
            "ok": True,
            "build_id": build_id,
            "bin_name": bin_name,
            "reverted_to_stock": str(build["exe_path"]),
        }

    def sweep_stale_upgrades(self) -> list[dict[str, Any]]:
        """Auto-revert any installed shim whose underlying stock binary was upgraded or removed (`H-3`)."""
        reverted: list[dict[str, Any]] = []
        for b in self.ledger.list_builds():
            if not b.get("installed"):
                continue
            stale, why = self._is_stock_binary_stale(b)
            if stale:
                self.revert(str(b["build_id"]))
                reverted.append({"build_id": b["build_id"], "bin_name": b["bin_name"], "reason": why})
        return reverted

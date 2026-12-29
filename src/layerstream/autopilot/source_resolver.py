"""Resolve a running executable path back to a rebuildable source tree, build command,
and test command across:
  1. Local Git / developer checkouts (`~/experiments`, Mach-O `OSO` debug object paths, Cargo
     `~/.cargo/.crates2.json` with preserved features, Go `go version -m`, CMake/Meson/Cargo/Zig/Make).
  2. Apple Silicon Homebrew packages (`/opt/homebrew/Cellar/<formula>/<ver>/...` -> `brew unpack --patch`
     with version-drift guard & keg `CMAKE_PREFIX_PATH` / `PKG_CONFIG_PATH`).
  3. Omarchy / Arch Linux packages (`pacman -Qo` -> official `pkgctl repo clone` or AUR `PKGBUILD`
     with zero-sudo `makepkg -od` extraction, `makepkg -efd` rebuild, and `pkg/<pkgname>/...` binary path).
  4. Honest skip classification for language interpreters (`python3`, `node`, `zsh`) and closed-source
     Apple SIP / `.app` binaries.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_MACOS_CLOSED_PREFIXES = (
    "/System/",
    "/usr/libexec/",
    "/usr/sbin/",
    "/sbin/",
    "/bin/",
    "/Library/Apple/",
)

_INTERPRETER_BIN_RE = re.compile(
    r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?|node|nodejs|ruby|perl|java|beam\.smp|zsh|bash|fish|sh|tmux)$",
    re.IGNORECASE,
)

_HOMEBREW_CELLAR_RE = re.compile(
    r"^(/opt/homebrew|/usr/local)/Cellar/([^/]+)/([^/]+)/(?:bin|libexec|sbin)/([^/]+)$"
)


@dataclass
class ResolvedTarget:
    exe_path: str
    real_exe_path: str
    bin_name: str
    optimizable: bool
    source_kind: str  # "local_git" | "cargo_installed" | "homebrew_formula" | "omarchy_pacman" | "interpreter_runtime" | "closed_source"
    package_or_repo: str
    version: str = ""
    repo_dir: str = ""
    build_system: str = ""
    fetch_source_cmd: str = ""
    build_cmd: str = ""
    test_cmd: str = ""
    built_binary_relpath: str = ""
    debuginfod_url: str = ""
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_repo_build_and_test(
    repo_root: Path,
    bin_name: str,
    *,
    cargo_features: list[str] | None = None,
    cargo_no_default_features: bool = False,
) -> tuple[str, str, str, str]:
    """Infer `(build_system, build_cmd, test_cmd, built_binary_relpath)` for a local source repository."""
    qbin = shlex.quote(bin_name)
    if (repo_root / "Cargo.toml").is_file():
        feat_flags = ""
        if cargo_no_default_features:
            feat_flags += " --no-default-features"
        if cargo_features:
            feat_flags += " --features " + shlex.quote(",".join(cargo_features))
        return (
            "cargo",
            f"cargo build --release --bin {qbin}{feat_flags}",
            f"cargo test --release --quiet{feat_flags}",
            f"target/release/{bin_name}",
        )
    if (repo_root / "build.zig").is_file():
        return (
            "zig",
            "zig build -Doptimize=ReleaseFast",
            "zig build test",
            f"zig-out/bin/{bin_name}",
        )
    if (repo_root / "meson.build").is_file():
        return (
            "meson",
            "meson setup build_xray --buildtype=release -Ddefault_library=static --wipe && ninja -C build_xray",
            "meson test -C build_xray --print-errorlogs",
            f"build_xray/{bin_name}",
        )
    if (repo_root / "CMakeLists.txt").is_file():
        return (
            "cmake",
            "cmake -S . -B build_xray -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF && cmake --build build_xray -j",
            "ctest --test-dir build_xray --output-on-failure",
            f"build_xray/{bin_name}",
        )
    if (repo_root / "go.mod").is_file():
        # `H-6`: Never pass `./...` with `-o <file>` (breaks multi-package Go modules)
        pkg_target = f"./cmd/{qbin}" if (repo_root / "cmd" / bin_name).is_dir() else "."
        return (
            "go",
            f"go build -o build_xray/{qbin} {pkg_target}",
            "go test ./...",
            f"build_xray/{bin_name}",
        )
    if (repo_root / "Makefile").is_file() or (repo_root / "GNUmakefile").is_file():
        return (
            "make",
            "make -j",
            "make test || make check",
            bin_name,
        )
    return ("unknown", "", "", "")


def _find_git_root(start_path: Path) -> Path | None:
    cur = start_path if start_path.is_dir() else start_path.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _lookup_macho_oso_git_root(real_exe: str) -> Path | None:
    """Inspect Mach-O `OSO` debug symbol entries to map an installed local binary back to its git repo (`M-5`)."""
    if platform.system() != "Darwin" or not Path(real_exe).is_file():
        return None
    nm_bin = shutil.which("nm") or "/usr/bin/nm"
    if not Path(nm_bin).is_file():
        return None
    try:
        cp = subprocess.run([nm_bin, "-pa", real_exe], capture_output=True, text=True, timeout=4)
        for ln in cp.stdout.splitlines():
            if " OSO " not in ln:
                continue
            oso_path = ln.split(" OSO ", 1)[1].strip()
            if "(" in oso_path and oso_path.endswith(")"):
                oso_path = oso_path.split("(", 1)[0]
            p = Path(oso_path)
            if p.exists():
                gr = _find_git_root(p)
                if gr is not None:
                    return gr
    except (OSError, subprocess.SubprocessError):
        pass
    return None


class SourceResolver:
    """Cross-platform binary-to-source resolver for Apple Silicon macOS and Omarchy Arch Linux."""

    def __init__(
        self,
        *,
        extra_search_roots: list[Path] | None = None,
        cargo_home: Path | None = None,
        pacman_bin: str | None = None,
    ) -> None:
        default_roots = [
            Path.home() / "experiments",
            Path.home() / "src",
            Path.home() / "code",
            Path.home() / "projects",
        ]
        self.extra_search_roots = [
            Path(p).expanduser()
            for p in (extra_search_roots if extra_search_roots is not None else default_roots)
        ]
        self.cargo_home = Path(cargo_home or os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        self.pacman_bin = pacman_bin if pacman_bin is not None else (shutil.which("pacman") or "")

    def resolve(self, exe_path: str) -> ResolvedTarget:
        raw = str(exe_path).strip()
        bin_name = Path(raw).name
        try:
            real_p = Path(raw).resolve()
            real = str(real_p)
        except OSError:
            real_p = Path(raw)
            real = raw

        if "/xray-optimized/store/" in real or "/overlay/store/" in real:
            return ResolvedTarget(
                exe_path=raw,
                real_exe_path=real,
                bin_name=bin_name,
                optimizable=False,
                source_kind="already_xray_optimized",
                package_or_repo=bin_name,
                reason="Already running an active X-Ray Autopilot one-click optimized build.",
            )

        # `H-7`: Never route language interpreters (`python3`, `node`, `zsh`) to CPython/V8 rebuilds
        if _INTERPRETER_BIN_RE.match(bin_name):
            return ResolvedTarget(
                exe_path=raw,
                real_exe_path=real,
                bin_name=bin_name,
                optimizable=False,
                source_kind="interpreter_runtime",
                package_or_repo=bin_name,
                reason=(
                    f"`{bin_name}` is a language interpreter/shell runtime; optimize the native C++/Rust/Metal/CUDA "
                    "extension workspace rather than rebuilding the interpreter executable."
                ),
            )

        if any(real.startswith(pfx) for pfx in _MACOS_CLOSED_PREFIXES):
            return ResolvedTarget(
                exe_path=raw,
                real_exe_path=real,
                bin_name=bin_name,
                optimizable=False,
                source_kind="closed_source",
                package_or_repo="apple-system",
                reason="Apple-signed macOS system binary (SIP-protected; no rebuildable source).",
            )

        if "/Applications/" in real and ".app/Contents/MacOS/" in real:
            if _find_git_root(real_p) is None:
                app_name = real.split("/Applications/", 1)[1].split(".app/", 1)[0]
                return ResolvedTarget(
                    exe_path=raw,
                    real_exe_path=real,
                    bin_name=bin_name,
                    optimizable=False,
                    source_kind="closed_source",
                    package_or_repo=app_name,
                    reason=f"Bundled macOS application ({app_name}.app) without local git source checkout.",
                )

        # 1. Direct local git repository ancestor OR Mach-O `OSO` debug symbol git root (`M-5`)
        git_root = _find_git_root(real_p) or _find_git_root(Path(raw)) or _lookup_macho_oso_git_root(real)
        if git_root is not None:
            bsys, bcmd, tcmd, rel_bin = detect_repo_build_and_test(git_root, bin_name)
            if bcmd:
                return ResolvedTarget(
                    exe_path=raw,
                    real_exe_path=real,
                    bin_name=bin_name,
                    optimizable=True,
                    source_kind="local_git",
                    package_or_repo=git_root.name,
                    repo_dir=str(git_root),
                    build_system=bsys,
                    build_cmd=bcmd,
                    test_cmd=tcmd,
                    built_binary_relpath=rel_bin,
                    reason=f"Resolved directly to local git workspace {git_root}.",
                )

        # 2. Apple Silicon Homebrew Cellar (`/opt/homebrew/Cellar/<formula>/<ver>/bin/<tool>`, `H-5`)
        m_brew = _HOMEBREW_CELLAR_RE.match(real)
        if m_brew:
            prefix, formula, ver, _ = m_brew.groups()
            receipt_p = Path(f"{prefix}/Cellar/{formula}/{ver}/INSTALL_RECEIPT.json")
            meta: dict[str, Any] = {
                "homebrew_prefix": prefix,
                "installed_version": ver,
                "build_env": {
                    "CMAKE_PREFIX_PATH": prefix,
                    "PKG_CONFIG_PATH": f"{prefix}/lib/pkgconfig:{prefix}/share/pkgconfig",
                },
            }
            if receipt_p.is_file():
                try:
                    rj = json.loads(receipt_p.read_text(encoding="utf-8"))
                    meta["source_tap"] = ((rj.get("source") or {}).get("tap")) or "homebrew/core"
                except (OSError, ValueError):
                    pass
            return ResolvedTarget(
                exe_path=raw,
                real_exe_path=real,
                bin_name=bin_name,
                optimizable=True,
                source_kind="homebrew_formula",
                package_or_repo=formula,
                version=ver,
                build_system="homebrew_unpack",
                fetch_source_cmd=f"brew unpack --patch {shlex.quote(formula)} --destdir {{worktree_parent}}",
                reason=f"Homebrew formula `{formula}` ({ver}) — source unpackable via `brew unpack --patch`.",
                metadata=meta,
            )

        # 3. Cargo `~/.cargo/.crates2.json` installed Rust tools (`H-6`: local cache / crates.io tarball + preserved features)
        crates2 = self.cargo_home / ".crates2.json"
        if crates2.is_file():
            try:
                cmeta = json.loads(crates2.read_text(encoding="utf-8")).get("installs") or {}
                for pkg_spec, info in cmeta.items():
                    bins = info.get("bins") or []
                    if bin_name not in bins:
                        continue
                    parts = pkg_spec.split()
                    crate_name = parts[0] if parts else bin_name
                    crate_ver = parts[1] if len(parts) > 1 else ""
                    src_tag = parts[2].strip("()") if len(parts) > 2 else ""
                    feats = [str(f) for f in (info.get("features") or []) if f]
                    no_def = bool(info.get("no_default_features", False))

                    if src_tag.startswith("path+file://"):
                        local_p = Path(src_tag[len("path+file://") :])
                        if local_p.is_dir():
                            bsys, bcmd, tcmd, rel_bin = detect_repo_build_and_test(
                                local_p, bin_name, cargo_features=feats, cargo_no_default_features=no_def
                            )
                            return ResolvedTarget(
                                exe_path=raw,
                                real_exe_path=real,
                                bin_name=bin_name,
                                optimizable=True,
                                source_kind="local_git",
                                package_or_repo=crate_name,
                                version=crate_ver,
                                repo_dir=str(local_p),
                                build_system=bsys,
                                build_cmd=bcmd,
                                test_cmd=tcmd,
                                built_binary_relpath=rel_bin,
                                reason=f"Cargo local `--path` install from {local_p}.",
                            )

                    _, bcmd, tcmd, rel_bin = detect_repo_build_and_test(
                        Path("."), bin_name, cargo_features=feats, cargo_no_default_features=no_def
                    )
                    # Check local `~/.cargo/registry/src/*/<crate>-<ver>` cache first (zero network!)
                    local_reg_matches = list(
                        (self.cargo_home / "registry/src").glob(f"*/{crate_name}-{crate_ver}")
                    )
                    meta_cargo = {
                        "crate_name": crate_name,
                        "crate_version": crate_ver,
                        "features": feats,
                        "no_default_features": no_def,
                        "local_registry_cache": str(local_reg_matches[0]) if local_reg_matches else "",
                    }
                    return ResolvedTarget(
                        exe_path=raw,
                        real_exe_path=real,
                        bin_name=bin_name,
                        optimizable=True,
                        source_kind="cargo_installed",
                        package_or_repo=crate_name,
                        version=crate_ver,
                        build_system="cargo",
                        build_cmd=bcmd if (Path(".") / "Cargo.toml").is_file() else (
                            f"cargo build --release --bin {shlex.quote(bin_name)}"
                            + (" --no-default-features" if no_def else "")
                            + (f" --features {shlex.quote(','.join(feats))}" if feats else "")
                        ),
                        test_cmd=(
                            "cargo test --release --quiet"
                            + (" --no-default-features" if no_def else "")
                            + (f" --features {shlex.quote(','.join(feats))}" if feats else "")
                        ),
                        built_binary_relpath=f"target/release/{bin_name}",
                        reason=f"Cargo-installed crate `{crate_name}` ({crate_ver}, features={feats}).",
                        metadata=meta_cargo,
                    )
            except (OSError, ValueError):
                pass

        # 4. Workspace folder search roots (`~/experiments/<name>`, etc.)
        for root in self.extra_search_roots:
            cand_repo = root / bin_name
            if (cand_repo / ".git").exists():
                bsys, bcmd, tcmd, rel_bin = detect_repo_build_and_test(cand_repo, bin_name)
                if bcmd:
                    return ResolvedTarget(
                        exe_path=raw,
                        real_exe_path=real,
                        bin_name=bin_name,
                        optimizable=True,
                        source_kind="local_git",
                        package_or_repo=cand_repo.name,
                        repo_dir=str(cand_repo),
                        build_system=bsys,
                        build_cmd=bcmd,
                        test_cmd=tcmd,
                        built_binary_relpath=rel_bin,
                        reason=f"Matched local workspace repository {cand_repo}.",
                    )

        # 5. Omarchy / Arch Linux `pacman -Qo <exe>` -> `pkgctl repo clone` or AUR `PKGBUILD` (`B-6`)
        if self.pacman_bin:
            resolved_pac = self._resolve_omarchy_pacman(raw, real, bin_name)
            if resolved_pac is not None:
                return resolved_pac

        return ResolvedTarget(
            exe_path=raw,
            real_exe_path=real,
            bin_name=bin_name,
            optimizable=False,
            source_kind="closed_source",
            package_or_repo=bin_name,
            reason="No local git checkout, Homebrew formula, Cargo crate, or Omarchy pacman/AUR PKGBUILD found.",
        )

    def _resolve_omarchy_pacman(self, raw: str, real: str, bin_name: str) -> ResolvedTarget | None:
        try:
            cp = subprocess.run(
                [self.pacman_bin, "-Qo", real],
                capture_output=True, text=True, timeout=5,
            )
            if cp.returncode != 0:
                return None
            m = re.search(r"is owned by\s+(\S+)\s+(\S+)", cp.stdout.strip())
            if not m:
                return None
            pkgname, pkgver = m.group(1), m.group(2)
            si = subprocess.run(
                [self.pacman_bin, "-Si", pkgname],
                capture_output=True, text=True, timeout=5,
            )
            is_official = si.returncode == 0
            if is_official:
                fetch_cmd = f"pkgctl repo clone --protocol=https {shlex.quote(pkgname)} {{worktree}}"
                src_note = f"Omarchy official Arch package `{pkgname}` ({pkgver}) via `pkgctl repo clone`"
            else:
                fetch_cmd = f"git clone https://aur.archlinux.org/{shlex.quote(pkgname)}.git {{worktree}}"
                src_note = f"Omarchy AUR package `{pkgname}` ({pkgver}) via AUR `PKGBUILD`"

            rel_in_pkg = real.lstrip("/") if real.startswith("/") else f"usr/bin/{bin_name}"
            return ResolvedTarget(
                exe_path=raw,
                real_exe_path=real,
                bin_name=bin_name,
                optimizable=True,
                source_kind="omarchy_pacman",
                package_or_repo=pkgname,
                version=pkgver,
                build_system="pkgbuild",
                fetch_source_cmd=fetch_cmd,
                # `B-6`: Zero-sudo `--nodeps` + `--noextract` so optimizer edits inside `src/` are preserved!
                build_cmd="makepkg --noextract --force --nodeps --nocheck --noconfirm",
                test_cmd="makepkg --noextract --force --nodeps --check --repackage --noconfirm",
                built_binary_relpath=f"pkg/{pkgname}/{rel_in_pkg}",
                debuginfod_url="https://debuginfod.archlinux.org",
                reason=src_note,
                metadata={
                    "is_official_arch_repo": is_official,
                    "extract_cmd": "makepkg --nobuild --nodeps --noconfirm",
                },
            )
        except (OSError, subprocess.SubprocessError):
            return None

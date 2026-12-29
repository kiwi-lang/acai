"""Podman / Docker sandbox backend.

Starts a container running ``acai mcp`` and proxies tool calls to it.
The container CLI (``podman`` or ``docker``) is auto-detected at
construction time but can be overridden.

Rootless Podman
~~~~~~~~~~~~~~~

The default (and recommended) mode is **rootless Podman**.  This runs
containers without root privileges.  Key adaptations:

* ``--userns=keep-id`` maps the host UID/GID into the container so
  bind-mounted files are owned by the current user.
* Port resolution handles multi-line output (IPv4 + IPv6) from
  ``podman port``.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time

from acai.worker.sandbox.base import Sandbox
from acai.orchestrator.config import SandboxConfig

log = logging.getLogger(__name__)

#: Label naming the ACAI process that started a sandbox: ``<pid>:<kernel start time>``.
OWNER_LABEL = "acai.owner"


def owner_tag(pid: int | None = None) -> str:
    from acai.hub.manager import proc_start_time

    pid = os.getpid() if pid is None else pid
    return f"{pid}:{proc_start_time(pid) or 0}"


def _owner_alive(tag: str) -> bool:
    from acai.hub.manager import proc_start_time

    try:
        pid, start = (int(x) for x in tag.split(":", 1))
    except ValueError:
        return False
    return proc_start_time(pid) == start


def parallel_env(cpus: int) -> dict[str, str]:
    """How many jobs the build / test tools run in a sandbox of *cpus* CPUs: the
    container sees every host core (``nproc``), so without these make, ninja
    (through cmake --build), ctest, pytest-xdist and OpenMP would size themselves
    for the whole machine, or run one job at a time."""
    if not cpus or cpus <= 0:
        return {}
    n = str(int(cpus))
    return {
        "ACAI_CPUS": n,
        "MAKEFLAGS": f"-j{n}",
        "CMAKE_BUILD_PARALLEL_LEVEL": n,
        "CTEST_PARALLEL_LEVEL": n,
        "PYTEST_XDIST_AUTO_NUM_WORKERS": n,
        "OMP_NUM_THREADS": n,
    }


def reap_orphans(runtime: str | None = None) -> list[str]:
    """Remove the ``acai-sandbox-*`` containers no live ACAI process owns: exited ones, ones
    without the owner label (started before it existed), ones whose owner is gone (acai.service
    is restarted with SIGKILL, so it never stops its sandboxes). Returns the names removed."""
    import re

    runtime = runtime or _detect_runtime()
    try:
        out = subprocess.run(
            [runtime, "ps", "-a", "--filter", "name=acai-sandbox-",
             "--format", "{{.Names}}\t{{.State}}\t{{.Labels}}"],
            capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("sandbox reaper: cannot list containers: %s", exc)
        return []
    removed = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3 or not parts[0].startswith("acai-sandbox-"):
            continue
        name, state, labels = parts[0], parts[1].lower(), parts[2]
        m = re.search(re.escape(OWNER_LABEL) + r"[:=](\d+:\d+)", labels)
        if state == "running" and m and _owner_alive(m.group(1)):
            continue
        rm = [runtime, "rm", "-f"] + (["-t", "3"] if os.path.basename(runtime) == "podman" else [])
        subprocess.run(rm + [name], capture_output=True, timeout=60)
        removed.append(name)
    if removed:
        log.info("sandbox reaper: removed %d orphaned sandbox(es): %s", len(removed), ", ".join(removed))
    return removed


def _detect_runtime() -> str:
    """Return ``"podman"`` or ``"docker"`` depending on what is on PATH."""
    for candidate in ("podman", "docker"):
        if shutil.which(candidate):
            return candidate
    raise RuntimeError("Neither podman nor docker found on PATH")


def _is_rootless(runtime: str) -> bool:
    """Detect whether the runtime is running in rootless mode."""
    if runtime != "podman":
        return False
    try:
        proc = subprocess.run(
            [runtime, "info", "--format", "{{.Host.Security.Rootless}}"],
            capture_output=True, text=True, timeout=10,
        )
        return proc.stdout.strip().lower() == "true"
    except Exception:
        return os.getuid() != 0


def _host_package_dir() -> str:
    """The directory of the acai package this server runs from.

    Derived from this file: ``acai.__file__`` is None when a stray
    ``site-packages/acai`` directory makes ``acai`` a namespace package.
    """
    here = os.path.abspath(__file__)  # <pkg>/worker/sandbox/container.py
    return os.path.dirname(os.path.dirname(os.path.dirname(here)))


def _find_repo_root() -> str | None:
    """Walk up from this file to find the directory containing ``Containerfile``."""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(10):
        if os.path.isfile(os.path.join(d, "Containerfile")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


class ContainerSandbox(Sandbox):
    """Manages a Podman/Docker container running ``acai mcp``.

    The project worktree is bind-mounted at the **same absolute path**
    inside the container so that file paths are consistent between
    host and sandbox.  One container is started per *session_id* and
    reused until :meth:`stop` is called.

    When *rootless* is ``True`` (the default for Podman), the
    container uses ``--userns=keep-id`` so that files created inside
    the container are owned by the host user — no root required.
    """

    def __init__(
        self,
        image: str = "acai-sandbox",
        container_port: int = 9200,
        runtime: str | None = None,
        rootless: bool | None = None,
        containerfile: str = "",
    ):
        self.container_port = container_port
        self.containerfile = containerfile
        self.runtime = runtime or _detect_runtime()
        if rootless is None:
            self.rootless = _is_rootless(self.runtime)
        else:
            self.rootless = rootless
        # Podman requires fully-qualified image names when no
        # unqualified-search registries are configured.
        if self.runtime == "podman" and "/" not in image:
            image = f"localhost/{image}"
        self.image = image
        self._container_name: str | None = None
        self._host_port: int | None = None
        self._project_path: str | None = None

    # ------------------------------------------------------------------
    # Sandbox interface
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        if self._container_name is None:
            return False
        return self._is_alive(self._container_name)

    @property
    def endpoint(self) -> str:
        if self._host_port is None:
            raise RuntimeError("sandbox not started")
        return f"http://127.0.0.1:{self._host_port}"

    def start(
        self,
        project_path: str,
        sandbox_config: SandboxConfig | None = None,
        session_id: str = "default",
        agent_name: str = "",
    ) -> None:
        name = f"acai-sandbox-{session_id}"

        if self._container_name == name and self.running:
            if self._project_path == project_path:
                log.debug("sandbox already running: %s", name)
                return
            log.info("project path changed, restarting sandbox")
            self.stop()

        self._kill_stale(name)
        self._ensure_image()

        cmd = self._build_run_cmd(name, project_path, sandbox_config)
        log.info("starting sandbox [%s]: %s", self.runtime, " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{self.runtime} run failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()}"
            )

        self._container_name = name
        self._project_path = project_path
        self._host_port = self._resolve_host_port(name)

        self._configure_git_identity(agent_name or "acai-agent")
        self._wait_healthy()
        log.info("sandbox ready  name=%s  endpoint=%s", name, self.endpoint)

    def stop(self) -> None:
        if self._container_name is None:
            return
        name = self._container_name
        log.info("stopping sandbox: %s", name)
        subprocess.run(
            [self.runtime, "stop", "-t", "5", name],
            capture_output=True, text=True,
        )
        subprocess.run(
            [self.runtime, "rm", "-f", name],
            capture_output=True, text=True,
        )
        self._container_name = None
        self._host_port = None
        self._project_path = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ensure_image(self) -> None:
        """Make sure ``self.image`` exists, building or pulling it if needed.

        * ``containerfile`` set: build it (context = the file's directory).
          Such a file should start ``FROM localhost/acai-sandbox`` (the image
          runs ACAI's tool server), so that base is built first when missing.
        * the default image (``acai-sandbox``): build acai's ``Containerfile``.
        * any other image: pull it. Never build acai's Containerfile under a
          project's tag.
        """
        if self._image_exists(self.image):
            return
        if self.containerfile:
            if not os.path.isfile(self.containerfile):
                raise RuntimeError(f"Sandbox containerfile {self.containerfile!r} does not exist")
            self._ensure_default_image()
            self._build(self.image, self.containerfile, os.path.dirname(self.containerfile))
            return
        if self._is_default_image(self.image):
            self._ensure_default_image(self.image)
            return
        log.info("sandbox image %r not found locally, pulling it", self.image)
        proc = subprocess.run([self.runtime, "pull", self.image], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Sandbox image {self.image!r} not found and could not be pulled: "
                f"{proc.stderr.strip()[-500:]}. Build it FROM localhost/acai-sandbox "
                f"(it must run ACAI's tool server), or set the project's containerfile.")

    def _image_exists(self, image: str) -> bool:
        proc = subprocess.run([self.runtime, "image", "inspect", image],
                              capture_output=True, text=True)
        return proc.returncode == 0

    @staticmethod
    def _is_default_image(image: str) -> bool:
        name = image.rsplit("/", 1)[-1]
        return name in ("acai-sandbox", "acai-sandbox:latest")

    def _ensure_default_image(self, tag: str = "") -> None:
        """Build acai's own image from its repo ``Containerfile`` when missing."""
        tag = tag or ("localhost/acai-sandbox" if self.runtime == "podman" else "acai-sandbox")
        if self._image_exists(tag):
            return
        repo_root = _find_repo_root()
        if repo_root is None:
            raise RuntimeError(
                f"Sandbox image {tag!r} not found and could not "
                f"locate Containerfile to auto-build it."
            )
        self._build(tag, os.path.join(repo_root, "Containerfile"), repo_root)

    def _build(self, tag: str, containerfile: str, context: str) -> None:
        log.info(
            "sandbox image %r not found — building from %s  (this may take a minute)",
            tag, containerfile,
        )
        build_cmd = [
            self.runtime, "build",
            "-t", tag,
            "-f", containerfile,
            context,
        ]
        build_proc = subprocess.Popen(
            build_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output_lines: list[str] = []
        assert build_proc.stdout is not None
        for line in build_proc.stdout:
            stripped = line.rstrip()
            output_lines.append(stripped)
            if stripped:
                log.info("sandbox build: %s", stripped)
        rc = build_proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"Failed to build sandbox image {tag!r} "
                f"(rc={rc}):\n" + "\n".join(output_lines[-20:])
            )
        log.info("sandbox image %r built successfully", tag)

    def _build_run_cmd(
        self,
        name: str,
        project_path: str,
        sandbox_config: SandboxConfig | None,
    ) -> list[str]:
        abs_path = os.path.abspath(project_path)
        cmd = [
            self.runtime, "run", "-d",
            "--name", name,
            "-p", f":{self.container_port}",
            "-v", f"{abs_path}:{abs_path}",
            "-w", abs_path,
            "--label", f"{OWNER_LABEL}={owner_tag()}",
        ]
        # The image bakes in a copy of acai (editable install at /opt/acai)
        # that is only built once: mount the host's package over it read-only
        # so the sandbox serves the same tools as the server calling it.
        cmd += ["-v", f"{_host_package_dir()}:/opt/acai/acai:ro"]

        if self.rootless:
            cmd += ["--userns=keep-id"]

        if sandbox_config is not None:
            if sandbox_config.memory_limit:
                # no swap on top: a runaway process is OOM-killed inside its
                # container instead of thrashing swap, which raises the whole
                # machine's memory pressure and trips the LLM server's memwatch
                cmd += ["--memory", sandbox_config.memory_limit,
                        "--memory-swap", sandbox_config.memory_limit]
            if sandbox_config.gpu:
                cmd += ["--device", "nvidia.com/gpu=all"]
            if not sandbox_config.network:
                cmd += ["--network", "none"]
            for p in sandbox_config.readonly_paths:
                cmd += ["-v", f"{p}:{p}:ro"]
            for p in sandbox_config.writable_paths:
                cmd += ["-v", f"{p}:{p}"]
            env = dict(parallel_env(sandbox_config.cpus))
            env.update(sandbox_config.env or {})
            if sandbox_config.cpus and sandbox_config.cpus > 0:
                cmd += ["--cpus", str(sandbox_config.cpus)]
            for k, v in env.items():
                cmd += ["-e", f"{k}={v}"]

        cmd.append(self.image)
        return cmd

    def _resolve_host_port(self, name: str) -> int:
        """Extract the host port from ``podman port`` / ``docker port``.

        Rootless Podman may return multiple lines (IPv4 + IPv6)::

            0.0.0.0:32768
            [::]:32768

        We take the first line and extract the port number.
        """
        proc = subprocess.run(
            [self.runtime, "port", name, str(self.container_port)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"failed to resolve port: {proc.stderr.strip()}")
        first_line = proc.stdout.strip().splitlines()[0]
        port_str = first_line.rsplit(":", 1)[-1]
        return int(port_str)

    def _wait_healthy(self, retries: int = 60, interval: float = 1.0) -> None:
        import requests

        url = f"{self.endpoint}/health"
        for i in range(retries):
            try:
                r = requests.get(url, timeout=2)
                if r.status_code == 200:
                    log.info("sandbox healthy after %d checks", i + 1)
                    return
            except requests.ConnectionError:
                pass

            if not self.running:
                logs = self._container_logs()
                raise RuntimeError(
                    f"Sandbox container exited before becoming healthy.\n"
                    f"Container logs:\n{logs}"
                )

            time.sleep(interval)

        logs = self._container_logs()
        raise RuntimeError(
            f"sandbox did not become healthy after {retries * interval:.0f}s\n"
            f"Container logs:\n{logs}"
        )

    def _is_alive(self, name: str) -> bool:
        proc = subprocess.run(
            [self.runtime, "inspect", "--format", "{{.State.Running}}", name],
            capture_output=True, text=True,
        )
        return proc.stdout.strip().lower() == "true"

    def _kill_stale(self, name: str) -> None:
        if self._is_alive(name):
            log.warning("removing stale sandbox container: %s", name)
            subprocess.run(
                [self.runtime, "stop", "-t", "3", name],
                capture_output=True,
            )
        subprocess.run(
            [self.runtime, "rm", "-f", name],
            capture_output=True,
        )

    def _configure_git_identity(self, agent_name: str) -> None:
        """Set git user.name and user.email inside the container.

        This makes every commit attributable to the specific agent
        that produced it.
        """
        email = f"{agent_name}@acai.localhost"
        for key, value in [("user.name", agent_name), ("user.email", email)]:
            proc = subprocess.run(
                [self.runtime, "exec", self._container_name,
                 "git", "config", "--global", key, value],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                log.warning("git config %s failed: %s", key, proc.stderr.strip())
        log.info("sandbox git identity: %s <%s>", agent_name, email)

    def _container_logs(self, tail: int = 50) -> str:
        if self._container_name is None:
            return "(no container)"
        proc = subprocess.run(
            [self.runtime, "logs", "--tail", str(tail), self._container_name],
            capture_output=True, text=True,
        )
        return (proc.stdout + proc.stderr).strip() or "(empty)"

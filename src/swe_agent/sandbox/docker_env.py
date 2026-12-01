"""Isolated Docker container sandbox for executing SWE-agent commands."""

from __future__ import annotations

import asyncio
import io
import posixpath
import tarfile
from pathlib import Path
from typing import Any

import docker
from docker.errors import DockerException, NotFound
from pydantic import BaseModel


class SandboxError(RuntimeError):
    """Raised when the Docker sandbox fails to start, execute, or access files."""


class CommandResult(BaseModel):
    """Normalized execution output from a sandboxed command."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False

    @property
    def combined_output(self) -> str:
        """Join non-empty stdout and stderr streams into a single string."""
        parts = [part.rstrip("\n") for part in (self.stdout, self.stderr) if part]
        return "\n".join(parts)


class DockerSandbox:
    """Isolated Docker container with strict resource and network limits."""

    def __init__(
        self,
        repo_path: str | Path,
        *,
        image: str = "python:3.12-slim",
        mem_limit: str = "2g",
        nano_cpus: int = 2_000_000_000,
        network_mode: str = "none",
        workdir: str = "/workspace",
        docker_client: docker.DockerClient | None = None,
    ) -> None:
        resolved_repo = Path(repo_path).resolve()
        if not resolved_repo.exists() or not resolved_repo.is_dir():
            raise SandboxError(f"Repository path does not exist or is not a directory: {repo_path}")

        self.repo_path = resolved_repo
        self.image = image
        self.mem_limit = mem_limit
        self.nano_cpus = nano_cpus
        self.network_mode = network_mode
        self.workdir = posixpath.normpath(workdir)
        self._owns_client = docker_client is None
        self._client = docker_client
        self._container: Any = None
        self.container_id: str | None = None

    def start(self) -> DockerSandbox:
        """Start the isolated Docker container and mount the repository."""
        if self._container is not None:
            return self

        try:
            if self._client is None:
                self._client = docker.from_env()

            self._container = self._client.containers.run(
                image=self.image,
                command=["sleep", "infinity"],
                detach=True,
                working_dir=self.workdir,
                network_mode=self.network_mode,
                mem_limit=self.mem_limit,
                nano_cpus=self.nano_cpus,
                security_opt=["no-new-privileges:true"],
                volumes={
                    str(self.repo_path): {
                        "bind": self.workdir,
                        "mode": "rw",
                    }
                },
            )
            self.container_id = self._container.id

            exec_result = self._container.exec_run(["mkdir", "-p", "/tmp/logs"])
            if exec_result.exit_code != 0:
                raise SandboxError("Failed to initialize /tmp/logs inside sandbox container.")
        except Exception as exc:
            self.stop()
            if isinstance(exc, SandboxError):
                raise
            raise SandboxError(f"Failed to start Docker sandbox: {exc}") from exc

        return self

    def stop(self) -> None:
        """Force-remove the container and close the Docker client if owned."""
        container = self._container
        self._container = None
        try:
            if container is not None:
                try:
                    container.remove(force=True)
                except NotFound:
                    pass
                except DockerException as exc:
                    raise SandboxError(f"Failed to remove sandbox container: {exc}") from exc
        finally:
            if self._owns_client and self._client is not None:
                self._client.close()
                self._client = None

    def __enter__(self) -> DockerSandbox:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    async def __aenter__(self) -> DockerSandbox:
        return await asyncio.to_thread(self.start)

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await asyncio.to_thread(self.stop)

    def _require_container(self) -> Any:
        if self._container is None:
            raise SandboxError("DockerSandbox is not started. Use 'with DockerSandbox(...)' first.")
        return self._container

    def _resolve_container_path(self, path: str, *, allow_tmp_logs: bool = True) -> str:
        raw = path.strip()
        if not raw:
            raise SandboxError("Container path must not be empty.")

        joined = raw if raw.startswith("/") else posixpath.join(self.workdir, raw)
        normalized = posixpath.normpath(joined)

        in_workspace = normalized == self.workdir or normalized.startswith(f"{self.workdir}/")
        in_tmp_logs = allow_tmp_logs and (
            normalized == "/tmp/logs" or normalized.startswith("/tmp/logs/")
        )
        if not (in_workspace or in_tmp_logs):
            raise SandboxError(f"Path '{path}' resolves outside allowed sandbox directories.")
        return normalized

    def exec_command(
        self,
        cmd: str,
        timeout: int = 60,
        workdir: str | None = None,
    ) -> CommandResult:
        """Execute a bash command inside the container with a hard timeout."""
        container = self._require_container()
        if timeout <= 0:
            raise ValueError("timeout must be a positive integer")

        target_workdir = (
            self._resolve_container_path(workdir, allow_tmp_logs=False)
            if workdir is not None
            else self.workdir
        )

        exec_result = container.exec_run(
            ["timeout", "-k", "5", str(timeout), "bash", "-c", cmd],
            workdir=target_workdir,
            demux=True,
        )

        output = exec_result.output
        if isinstance(output, tuple) and len(output) == 2:
            stdout_bytes, stderr_bytes = output
        else:
            stdout_bytes, stderr_bytes = output, None

        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""

        exit_code = int(exec_result.exit_code if exec_result.exit_code is not None else 1)
        timed_out = exit_code == 124
        if timed_out and not stderr:
            stderr = f"Command timed out after {timeout} seconds."

        return CommandResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
        )

    def read_file(self, path: str) -> str:
        """Read a UTF-8 file from /workspace or /tmp/logs inside the container."""
        container = self._require_container()
        resolved = self._resolve_container_path(path, allow_tmp_logs=True)

        try:
            stream, _ = container.get_archive(resolved)
        except NotFound as exc:
            raise FileNotFoundError(f"File not found in sandbox: {resolved}") from exc
        except DockerException as exc:
            raise SandboxError(f"Failed to read '{resolved}' from sandbox: {exc}") from exc

        archive_bytes = b"".join(stream)
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        break
                    return extracted.read().decode("utf-8", errors="replace")

        raise FileNotFoundError(f"Path in sandbox is not a regular file: {resolved}")

    def write_file(self, path: str, content: str) -> None:
        """Write UTF-8 text to a file in /workspace or /tmp/logs inside the container."""
        container = self._require_container()
        resolved = self._resolve_container_path(path, allow_tmp_logs=True)
        parent_dir = posixpath.dirname(resolved)
        filename = posixpath.basename(resolved)
        if not filename:
            raise SandboxError(f"Invalid file target path: {resolved}")

        mkdir_result = container.exec_run(["mkdir", "-p", parent_dir])
        if mkdir_result.exit_code != 0:
            raise SandboxError(f"Failed to create directory '{parent_dir}' in sandbox.")

        payload = content.encode("utf-8")
        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w") as tar:
            info = tarfile.TarInfo(name=filename)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))

        tar_buffer.seek(0)
        try:
            ok = container.put_archive(parent_dir, tar_buffer.getvalue())
        except DockerException as exc:
            raise SandboxError(f"Failed to write '{resolved}' in sandbox: {exc}") from exc
        if not ok:
            raise SandboxError(f"Docker rejected archive write to '{resolved}'.")

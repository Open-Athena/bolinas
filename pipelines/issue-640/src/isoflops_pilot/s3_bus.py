"""Single-writer-per-key S3 (and local-dir) dispatch bus and CoreWeave S3 credential manager."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class SsoExpiredError(RuntimeError):
    """Raised when cloudflared Iris SSO token is missing or expired."""


class CoreWeaveS3Session:
    """Manages auto-renewed temporary CoreWeave S3 credentials on oa-dev-3 via Iris auth.

    Inside Iris jobs, LOTA auto-mints and renews credentials so this session is a no-op.
    """

    def __init__(
        self,
        *,
        iris_bin: str = "iris",
        refresh_margin_seconds: float = 900.0,
        duration_seconds: int = 36000,
    ) -> None:
        self._iris_bin = iris_bin
        self._refresh_margin = float(refresh_margin_seconds)
        self._duration_seconds = int(duration_seconds)
        self._creds_path: Path | None = None
        self._expires_epoch: float = 0.0
        self._in_iris_job = bool(
            os.environ.get("IRIS_TASK_ID")
            or os.environ.get("IRIS_JOB_ID")
            or os.environ.get("AWS_EC2_METADATA_DISABLED") == "false"
        )

    @staticmethod
    def check_cloudflared_token() -> bool:
        """Return True iff cached cloudflared JWT for https://iris.oa.dev is present."""
        cf_bin = Path.home() / ".local" / "bin" / "cloudflared"
        exe = str(cf_bin) if cf_bin.is_file() else "cloudflared"
        try:
            proc = subprocess.run(
                [exe, "access", "token", "-app=https://iris.oa.dev"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return proc.returncode == 0 and proc.stdout.strip().startswith("eyJ")
        except (OSError, subprocess.SubprocessError):
            return False

    def ensure_credentials(self, *, force: bool = False) -> None:
        """Mint or refresh CoreWeave S3 credentials when running outside an Iris job."""
        if self._in_iris_job:
            return
        now = time.time()
        if (
            not force
            and self._creds_path is not None
            and self._creds_path.is_file()
            and (self._expires_epoch - now) > self._refresh_margin
        ):
            return

        if not self.check_cloudflared_token():
            raise SsoExpiredError(
                "cloudflared SSO token for https://iris.oa.dev is missing or expired"
            )

        proc = subprocess.run(
            [
                self._iris_bin,
                "--cluster=marin",
                "auth",
                "cw-s3-creds",
                "--duration",
                str(self._duration_seconds),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            # Retry without --duration if older CLI doesn't accept it.
            proc = subprocess.run(
                [self._iris_bin, "--cluster=marin", "auth", "cw-s3-creds"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        if proc.returncode != 0:
            raise SsoExpiredError(
                f"iris auth cw-s3-creds failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )

        payload = json.loads(proc.stdout)
        access_key = payload["AccessKeyId"]
        secret_key = payload["SecretAccessKey"]
        session_token = payload.get("SessionToken", "")
        exp_raw = payload.get("Expiration", "")
        if exp_raw:
            exp_dt = datetime.fromisoformat(exp_raw)
            self._expires_epoch = exp_dt.astimezone(UTC).timestamp()
        else:
            self._expires_epoch = now + 3600.0

        if self._creds_path is None:
            fd, tmp = tempfile.mkstemp(prefix="marin-cw-exp628-", suffix=".ini")
            os.close(fd)
            os.chmod(tmp, 0o600)
            self._creds_path = Path(tmp)

        lines = [
            "[coreweave]",
            f"aws_access_key_id={access_key}",
            f"aws_secret_access_key={secret_key}",
        ]
        if session_token:
            lines.append(f"aws_session_token={session_token}")
        tmp_write = self._creds_path.with_suffix(".tmp")
        tmp_write.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.chmod(tmp_write, 0o600)
        os.replace(tmp_write, self._creds_path)

        for key in (
            "CW_KEY_ID",
            "CW_KEY_SECRET",
            "CW_SESSION_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_CONFIG_FILE",
        ):
            os.environ.pop(key, None)
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(self._creds_path)
        os.environ["AWS_PROFILE"] = "coreweave"

        # Configure CoreWeave S3 endpoint + virtual-hosted addressing and clear cached handles.
        try:
            import fsspec
            from rigging.filesystem.s3_compat import configure_coreweave_s3

            configure_coreweave_s3()
            fsspec.filesystem("s3").clear_instance_cache()
        except (ImportError, OSError, RuntimeError) as exc:
            log.debug("Ignoring CoreWeave S3 configure warning: %s", exc)
        log.info(
            "Refreshed CoreWeave S3 credentials (expires %s)",
            exp_raw or "unknown",
        )

    def close(self) -> None:
        if self._creds_path is not None:
            self._creds_path.unlink(missing_ok=True)
            self._creds_path = None


class BusClient:
    """Single-writer-per-key S3 or local filesystem bus client."""

    def __init__(
        self,
        root_uri: str,
        *,
        s3_session: CoreWeaveS3Session | None = None,
    ) -> None:
        self.root_uri = root_uri.rstrip("/")
        self.is_s3 = self.root_uri.startswith("s3://")
        self._s3_session = s3_session
        if not self.is_s3:
            Path(self.root_uri).mkdir(parents=True, exist_ok=True)

    def _prepare(self) -> None:
        if self.is_s3 and self._s3_session is not None:
            self._s3_session.ensure_credentials()

    def uri_for(self, rel_path: str) -> str:
        rel = rel_path.lstrip("/")
        return f"{self.root_uri}/{rel}"

    def _sp(self, rel_path: str) -> Any:
        from rigging.filesystem.storage_path import StoragePath

        self._prepare()
        return StoragePath(self.uri_for(rel_path))

    def exists(self, rel_path: str) -> bool:
        if not self.is_s3:
            return (Path(self.root_uri) / rel_path.lstrip("/")).exists()
        return bool(self._sp(rel_path).exists())

    def write_text(self, rel_path: str, text: str) -> str:
        uri = self.uri_for(rel_path)
        if not self.is_s3:
            dst = Path(uri)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, dst)
            return uri
        self._sp(rel_path).write_text(text)
        return uri

    def read_text(self, rel_path: str) -> str | None:
        if not self.is_s3:
            src = Path(self.uri_for(rel_path))
            if not src.is_file():
                return None
            return src.read_text(encoding="utf-8")
        # Single-writer S3 keys (e.g. heartbeats) may rotate ETag mid-read; retry twice.
        for attempt in range(3):
            sp = self._sp(rel_path)
            if not sp.exists():
                return None
            try:
                return str(sp.read_text())
            except OSError as exc:
                if attempt < 2 and "FileExpired" in type(exc).__name__:
                    time.sleep(0.1)
                    continue
                raise
        return None

    def write_json(self, rel_path: str, payload: dict[str, Any]) -> str:
        text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        return self.write_text(rel_path, text)

    def read_json(self, rel_path: str) -> dict[str, Any] | None:
        txt = self.read_text(rel_path)
        if txt is None:
            return None
        return dict(json.loads(txt))

    def upload_file(self, local_path: Path, rel_path: str) -> str:
        uri = self.uri_for(rel_path)
        if not self.is_s3:
            dst = Path(uri)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
            shutil.copy2(local_path, tmp)
            os.replace(tmp, dst)
            return uri
        sp = self._sp(rel_path)
        with local_path.open("rb") as src_fh, sp.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)
        return uri

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        if not self.is_s3:
            src = Path(self.uri_for(rel_path))
            if not src.is_file():
                return False
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, local_path)
            return True
        sp = self._sp(rel_path)
        if not sp.exists():
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("rb") as src_fh, local_path.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)
        return True

    def list_files(self, rel_prefix: str, *, suffix: str = ".json") -> list[str]:
        """Return sorted relative paths under rel_prefix ending with suffix."""
        rel_clean = rel_prefix.strip("/")
        if not self.is_s3:
            base = Path(self.root_uri) / rel_clean
            if not base.exists():
                return []
            out = []
            for p in base.rglob("*"):
                if p.is_file() and p.name.endswith(suffix) and not p.name.startswith("."):
                    out.append(p.relative_to(Path(self.root_uri)).as_posix())
            out.sort()
            return out

        self._prepare()
        from rigging.filesystem.storage_path import StoragePath

        pattern_sp = StoragePath(f"{self.uri_for(rel_clean)}/**/*{suffix}")
        root_prefix = self.root_uri + "/"
        found: list[str] = []
        for item in pattern_sp.glob():
            uri = str(item)
            if uri.startswith(root_prefix):
                found.append(uri[len(root_prefix) :])
        found.sort()
        return found

    # --- Single-writer typed helpers ---

    def write_assignment(
        self, pod_id: str, slot: int, trial_id: str, payload: dict[str, Any]
    ) -> str:
        return self.write_json(f"assign/{pod_id}/gpu{slot}/{trial_id}.json", payload)

    def list_slot_assignments(self, pod_id: str, slot: int) -> list[str]:
        return self.list_files(f"assign/{pod_id}/gpu{slot}", suffix=".json")

    def write_heartbeat(self, pod_id: str, slot: int, payload: dict[str, Any]) -> str:
        return self.write_json(f"heartbeats/{pod_id}/gpu{slot}.json", payload)

    def list_heartbeats(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rel in self.list_files("heartbeats", suffix=".json"):
            try:
                data = self.read_json(rel)
            except OSError as exc:
                log.debug("Skipping transiently overwritten heartbeat %s: %s", rel, exc)
                continue
            if data is not None:
                out.append(data)
        return out

    def write_result(self, trial_id: str, payload: dict[str, Any]) -> str:
        return self.write_json(f"results/{trial_id}.json", payload)

    def read_result(self, trial_id: str) -> dict[str, Any] | None:
        return self.read_json(f"results/{trial_id}.json")

    def list_result_paths(self) -> list[str]:
        return self.list_files("results", suffix=".json")

    def write_milestone(
        self, trial_id: str, horizon_name: str, payload: dict[str, Any]
    ) -> str:
        return self.write_json(f"milestones/{trial_id}/{horizon_name}.json", payload)

    def write_fleet_median(self, payload: dict[str, Any]) -> str:
        return self.write_json("fleet/median_step_sec.json", payload)

    def read_fleet_median(self) -> dict[str, Any] | None:
        return self.read_json("fleet/median_step_sec.json")

    def write_stop_sentinel(self, pod_id: str | None = None) -> str:
        if pod_id is None:
            return self.write_json("control/GLOBAL_STOP.json", {"stop": True, "ts": time.time()})
        return self.write_json(
            f"control/{pod_id}/STOP.json", {"stop": True, "pod_id": pod_id, "ts": time.time()}
        )

    def has_stop_sentinel(self, pod_id: str | None = None) -> bool:
        if self.exists("control/GLOBAL_STOP.json"):
            return True
        return bool(pod_id is not None and self.exists(f"control/{pod_id}/STOP.json"))

    def has_wandb_uploaded(self, wandb_run_id: str) -> bool:
        return self.exists(f"wandb_state/uploaded/{wandb_run_id}.json")

    def mark_wandb_uploaded(self, wandb_run_id: str, payload: dict[str, Any]) -> str:
        return self.write_json(f"wandb_state/uploaded/{wandb_run_id}.json", payload)

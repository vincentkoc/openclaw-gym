"""OpenClaw installed agent for Harbor 0.27 with a host-side training policy."""

import asyncio
import json
import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.installed.openclaw import OpenClaw
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from openclaw_gym.episode import Decide
from openclaw_gym.manifest import Manifest
from openclaw_gym.policy import BRIDGE, EVENTS, as_stream, launch

ROOT = "/installed-agent/gym"
TARBALL = "/installed-agent/openclaw.tgz"


class PolicyAgent(OpenClaw):
    plan: Manifest
    package: Path
    decide: Decide
    private: Path

    async def _upload(self, env: BaseEnvironment, src: Path, dest: str) -> None:
        # An unset agent user inherits the image USER. Harbor copies as root.
        staging = "/installed-agent/gym-transfer"
        await env.upload_file(src, staging)
        await self.exec_as_root(
            env,
            f"chmod 600 {staging} && chown {self.owner} {staging} && mv -T {staging} {shlex.quote(dest)}",
        )

    async def install(self, environment: BaseEnvironment) -> None:
        identity = await self.exec_as_agent(
            environment, "id -u && id -g && test -w . && echo writable || echo readonly"
        )
        match = re.fullmatch(
            r"(\d+)\s+(\d+)\s+(writable|readonly)\s*", identity.stdout or ""
        )
        if not match:
            raise RuntimeError("cannot resolve effective agent identity")
        self.owner = f"{match[1]}:{match[2]}"
        self.workspace_writable = match[3] == "writable"
        await self.exec_as_root(
            environment, f"mkdir -m 700 {ROOT} && chown {self.owner} {ROOT}"
        )
        await self._upload(environment, self.package, TARBALL)
        digest = self.plan.openclaw.digest.removeprefix("sha256:")
        await self.exec_as_agent(
            environment, f"echo '{digest}  {TARBALL}' | sha256sum -c -"
        )

        node = await environment.exec(
            "node -p 'process.versions.node' && command -v npm"
        )
        if node.return_code == 0 and re.match(r"^(24|26)\.", node.stdout or ""):
            self.node_prefix = ""
            self.package_root = f"{ROOT}/node_modules/openclaw"
            await self.exec_as_agent(
                environment,
                f"npm install --prefix {ROOT} --ignore-scripts --no-audit --no-fund {TARBALL}",
            )
        else:
            # For task images without Node, keep Harbor's native nvm installer.
            self.node_prefix = ". ~/.nvm/nvm.sh && nvm use --silent 24 && "
            self.package_root = '"$(npm root -g)/openclaw"'
            self._version = f"file:{TARBALL}"
            try:
                await super().install(environment)
            finally:
                self._version = self.plan.openclaw.version
        await self._upload(environment, BRIDGE, f"{ROOT}/bridge.mjs")

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        job = launch(
            self.plan,
            self.render_instruction(instruction),
            self._build_full_openclaw_config(),
        )
        requests = 0
        with TemporaryDirectory() as tmp:
            transfer = Path(tmp) / "transfer"
            await asyncio.to_thread(transfer.write_text, json.dumps(job))
            await self._upload(environment, transfer, f"{ROOT}/job.json")

            async def respond(line: str, stream: str) -> None:
                nonlocal requests
                match = re.fullmatch(r"gym-request (\d+)\s*", line)
                if not match:
                    return
                requests += 1
                if int(match[1]) != requests:
                    raise RuntimeError("out-of-order policy request")
                await environment.download_file(
                    f"{ROOT}/request-{requests}.json", transfer
                )
                request = json.loads(await asyncio.to_thread(transfer.read_bytes))
                action = await self.decide(request)
                await asyncio.to_thread(transfer.write_bytes, as_stream(action))
                await self._upload(
                    environment, transfer, f"{ROOT}/reply-{requests}.sse"
                )

            # Harbor applies max_timeout_sec only to tasks with an agent deadline.
            async with asyncio.timeout(self.plan.limits.agent_sec):
                with environment.scoped_output_callback(respond):
                    await self.exec_as_agent(
                        environment,
                        f"{self.node_prefix}node {ROOT}/bridge.mjs {ROOT} {self.package_root}",
                    )
        await environment.download_file(
            f"{ROOT}/runtime.json", self.private / "runtime.json"
        )
        runtime = json.loads(
            await asyncio.to_thread((self.private / "runtime.json").read_bytes)
        )
        context.metadata = {
            "runtime": runtime,
            "uid": int(self.owner.split(":")[0]),
            "workspace_writable": self.workspace_writable,
        }
        if runtime["requests"] != requests or not requests or not runtime["agentOk"]:
            raise RuntimeError("incomplete OpenClaw decision exchange")
        await environment.download_file(
            f"{ROOT}/openclaw.txt", self.private / "openclaw.json"
        )
        envelope = json.loads(
            await asyncio.to_thread((self.private / "openclaw.json").read_bytes)
        )
        meta = envelope["meta"]
        if (
            meta.get("aborted")
            or meta["agentMeta"].get("agentHarnessId") != "openclaw"
            or meta.get("stopReason") == "error"
        ):
            raise RuntimeError("embedded OpenClaw did not complete")
        if runtime["exported"]:
            await environment.download_file(
                f"{ROOT}/{EVENTS}", self.private / "events.jsonl"
            )

"""OpenClaw installed agent for Harbor 0.27 with a host-side training policy."""

import asyncio
import json
import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.installed.openclaw import OpenClaw, _nvm24
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from openclaw_gym.accounting import Usage, observed_totals
from openclaw_gym.episode import Decide, Send, StreamingDecision
from openclaw_gym.manifest import NODE_VERSION, Manifest, Package
from openclaw_gym.policy import BRIDGE, EVENTS, as_stream, launch
from openclaw_gym.streaming import replies

ROOT = "/installed-agent/gym"
TARBALL = "/installed-agent/openclaw.tgz"
ATIF_TARBALL = "/installed-agent/openclaw-atif.tgz"
NVM_INSTALL = (
    'export NVM_DIR="${NVM_DIR:-$HOME/.nvm}" && . "$NVM_DIR/nvm.sh" && nvm install 24'
)


class PolicyAgent(OpenClaw):
    _HEADLESS_TOOL_DENY = (*OpenClaw._HEADLESS_TOOL_DENY, "ask_user")

    plan: Manifest
    package: Path
    exporter_package: Path | None = None
    decide: Decide
    private: Path

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        # Only replace the two outer forms used by Harbor 0.27's installer.
        pin = self.plan.node_version
        if pin and command == NVM_INSTALL:
            command = NVM_INSTALL.removesuffix("24") + pin
        elif pin and command.startswith(_nvm24("")):
            command = f". ~/.nvm/nvm.sh && nvm use {pin} && " + command.removeprefix(
                _nvm24("")
            )
        return await super().exec_as_agent(
            environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
        )

    async def _upload(self, env: BaseEnvironment, src: Path, dest: str) -> None:
        # An unset agent user inherits the image USER. Harbor copies as root.
        staging = "/installed-agent/gym-transfer"
        await env.upload_file(src, staging)
        await self.exec_as_root(
            env,
            f"chmod 600 {staging} && chown {self.owner} {staging} && mv -T {staging} {shlex.quote(dest)}",
        )

    async def _stage_package(
        self, env: BaseEnvironment, package: Package, path: Path, target: str
    ) -> None:
        await self._upload(env, path, target)
        digest = package.digest.removeprefix("sha256:")
        await self.exec_as_agent(env, f"echo '{digest}  {target}' | sha256sum -c -")

    async def _can_use_image_node(self, environment: BaseEnvironment) -> bool:
        if self.plan.evaluation:
            # The reference installs both source packages under the pinned nvm runtime.
            return False
        node = await environment.exec(
            "node -p 'process.versions.node' && command -v npm"
        )
        installed = (node.stdout or "").partition("\n")[0].strip()
        return (
            node.return_code == 0
            and re.fullmatch(NODE_VERSION, installed) is not None
            and self.plan.node_version in (None, installed)
        )

    async def install(self, environment: BaseEnvironment) -> None:
        identity = await self.exec_as_agent(
            environment, "id -u && id -g && test -w . && echo writable || echo readonly"
        )
        match = re.fullmatch(
            r"([0-9]+)\s+([0-9]+)\s+(writable|readonly)\s*", identity.stdout or ""
        )
        if not match:
            raise RuntimeError("cannot resolve effective agent identity")
        self.uid, self.gid = int(match[1]), int(match[2])
        self.owner = f"{self.uid}:{self.gid}"
        self.workspace_writable = match[3] == "writable"
        await self.exec_as_root(
            environment, f"mkdir -m 700 {ROOT} && chown {self.owner} {ROOT}"
        )
        await self._stage_package(
            environment, self.plan.openclaw, self.package, TARBALL
        )

        pin = self.plan.node_version
        if await self._can_use_image_node(environment):
            self.node_prefix = ""
            self.package_root = f"{ROOT}/node_modules/openclaw"
            await self.exec_as_agent(
                environment,
                f"npm install --prefix {ROOT} --ignore-scripts --no-audit --no-fund {TARBALL}",
            )
        else:
            self.node_prefix = f". ~/.nvm/nvm.sh && nvm use --silent {pin or '24'} && "
            self.package_root = '"$(npm root -g)/openclaw"'
            self._version = f"file:{TARBALL}"
            try:
                await super().install(environment)
            finally:
                self._version = self.plan.openclaw.version
        if self.plan.evaluation:
            if self.exporter_package is None:
                raise ValueError("missing pinned exporter")
            await self._stage_package(
                environment,
                self.plan.evaluation.exporter,
                self.exporter_package,
                ATIF_TARBALL,
            )
            await self.exec_as_agent(
                environment, _nvm24(f"npm install --global file:{ATIF_TARBALL}")
            )
        probe = await self.exec_as_agent(
            environment,
            f"{self.node_prefix}node -p 'process.versions.node' && npm --version",
        )
        versions = (probe.stdout or "").splitlines()
        if (
            len(versions) != 2
            or not versions[1]
            or not re.fullmatch(NODE_VERSION, versions[0])
            or (pin and versions[0] != pin)
        ):
            raise RuntimeError("Could not verify requested Node/npm runtime")
        self.node, self.npm = versions
        await self._upload(environment, BRIDGE, f"{ROOT}/bridge.mjs")

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        job = launch(
            self.plan,
            self.render_instruction(instruction),
            self._build_full_openclaw_config(),
            workspace_writable=self.workspace_writable,
        )
        if self.plan.evaluation:
            job["setup"] = shlex.split(self._SETUP_CLI)[1:]
            job["agentFlags"] = shlex.split(self.build_cli_flags())
            job["logs"] = self._CONTAINER_LOGS_AGENT
        usage: list[Usage] = []
        context.metadata = {
            "runtime": {"node": self.node, "npm": self.npm},
            "uid": self.uid,
            "gid": self.gid,
            "workspace_writable": self.workspace_writable,
        }
        with TemporaryDirectory() as tmp:
            transfer = Path(tmp) / "transfer"
            request_path = Path(tmp) / "request"
            await asyncio.to_thread(transfer.touch, mode=0o600, exist_ok=False)
            await asyncio.to_thread(transfer.write_text, json.dumps(job))
            await self._upload(environment, transfer, f"{ROOT}/job.json")

            async def respond(requests: int, send: Send | None = None) -> None:
                if requests != len(usage) + 1:
                    raise RuntimeError("out-of-order policy request")
                await environment.download_file(
                    f"{ROOT}/request-{requests}.json", request_path
                )
                request = json.loads(await asyncio.to_thread(request_path.read_bytes))
                if send is not None:
                    if not isinstance(self.decide, StreamingDecision):
                        raise RuntimeError("missing streaming decision handler")
                    action = await self.decide(request, send=send)
                else:
                    action = await self.decide(request)
                    await asyncio.to_thread(transfer.write_bytes, as_stream(action))
                    await self._upload(
                        environment, transfer, f"{ROOT}/reply-{requests}.sse"
                    )
                usage.append(Usage.observed(action))

            async def buffered(line: str, stream: str) -> None:
                if match := re.fullmatch(r"gym-request (\d+)\s*", line):
                    await respond(int(match[1]))

            # Harbor applies max_timeout_sec only to tasks with an agent deadline.
            async with asyncio.timeout(self.plan.limits.agent_sec):
                with (
                    replies(respond)
                    if self.plan.incremental
                    else environment.scoped_output_callback(buffered)
                ):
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
        context.metadata["runtime"].update(runtime)
        if runtime["requests"] != len(usage) or not usage or not runtime["agentOk"]:
            raise RuntimeError("incomplete OpenClaw decision exchange")
        _, totals = observed_totals(usage)
        context.n_input_tokens = totals["input"]
        context.n_cache_tokens = totals["cached"]
        context.n_output_tokens = totals["output"]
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
        if not self.plan.evaluation and runtime["exported"]:
            await environment.download_file(
                f"{ROOT}/{EVENTS}", self.private / "events.jsonl"
            )

    def populate_context_post_run(self, context: AgentContext) -> None:
        # The frozen mode reads the pinned family receipt after log download.
        # Never let Harbor synthesize a second trajectory from a CLI envelope.
        if not self.plan.evaluation:
            super().populate_context_post_run(context)

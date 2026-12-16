"""Shared loopback transport for the OpenEnv client examples."""

import asyncio
import socket

import pytest


@pytest.fixture
def on_loopback():
    import uvicorn

    def run(api, client):
        server = uvicorn.Server(uvicorn.Config(api, log_level="error"))

        async def serve():
            with socket.create_server(("127.0.0.1", 0)) as sock:
                task = asyncio.create_task(server.serve(sockets=[sock]))
                try:
                    async with asyncio.timeout(15):
                        while not server.started:
                            if task.done():
                                task.result()
                                pytest.fail("OpenEnv worker stopped before startup")
                            await asyncio.sleep(0.01)
                        return await asyncio.to_thread(client, sock.getsockname()[1])
                finally:
                    server.should_exit = True
                    await task

        return asyncio.run(serve())

    return run

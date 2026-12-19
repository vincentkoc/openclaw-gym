"""Exercise real screenshot recognition and input on an offline Chrome page."""

import asyncio

from playwright.async_api import async_playwright

from examples import computer_use


def test_browser_submits_only_what_the_policy_saw(monkeypatch, tmp_path):
    async def check():
        async with (
            async_playwright() as driver,
            await driver.chromium.launch(channel="chrome") as browser,
        ):
            page = await browser.new_page(
                viewport=computer_use.VIEWPORT, device_scale_factor=1, offline=True
            )
            errors = []
            page.on("pageerror", errors.append)
            assert not await page.evaluate("navigator.onLine")
            for mode, seed in (("click", 31), ("type", 42)):
                screen = tmp_path / f"{mode}.png"
                reward = await computer_use.play(page, mode, seed, screen)
                assert reward == 1, (
                    mode,
                    computer_use.pears(screen.read_bytes()),
                    errors,
                )
                selected = await page.locator('[aria-pressed="true"]').all()
                assert [
                    await item.get_attribute("aria-label") for item in selected
                ] == (["pear"] * 3 if mode == "click" else [])
            assert computer_use.pears((tmp_path / "click.png").read_bytes()) != (
                computer_use.pears((tmp_path / "type.png").read_bytes())
            )

            # Browser color profiles can shift the RGB values in a screenshot.
            await page.add_style_tag(content="main { filter: brightness(97%) }")
            shifted = computer_use.pears(await page.screenshot())
            assert len(shifted) == 3

            # Missing every pear must submit zero and lose the episode.
            monkeypatch.setattr(computer_use, "pears", lambda screen: [])
            assert await computer_use.play(page, "click", 31) == 0
            assert not errors

    asyncio.run(check())

"""Play Gym's fruit task in an offline Chrome tab using only a screenshot."""

import argparse
import asyncio
import random
from io import BytesIO
from itertools import groupby
from pathlib import Path
from statistics import mean

from PIL import Image
from playwright.async_api import Page, ViewportSize, async_playwright

import openclaw_gym as gym

PAGE = Path(__file__).with_name("fruit.html")
VIEWPORT: ViewportSize = {"width": 840, "height": 412}
SHELF_Y = 242


def pears(png: bytes) -> list[int]:
    """Locate the gold fruit along a horizontal line through the five cards."""
    image = Image.open(BytesIO(png)).convert("RGB")
    line = image.crop((0, SHELF_Y, image.width, SHELF_Y + 1)).tobytes()

    def gold(x: int) -> bool:
        # Color profiles change exact channel values. Pears stay redder than
        # limes, brighter than kiwi skins and more saturated than the cards.
        red, green, blue = line[3 * x : 3 * x + 3]
        return red > 190 and red - green > 25 and green - blue > 55

    stripes = groupby(range(image.width), key=gold)
    return [round(mean(pixels)) for is_pear, pixels in stripes if is_pear]


async def submit(page: Page, png: bytes, mode: str) -> None:
    positions = pears(png)
    if mode == "click":
        for x in positions:
            await page.mouse.click(x, SHELF_Y)
    else:
        await page.mouse.dblclick(76, 360)
        await page.keyboard.type(str(len(positions)))
    await page.mouse.click(714, 360)


async def play(
    page: Page, mode: str, seed: int, screenshot: Path | None = None
) -> float:
    async with gym.demo() as episode:
        await episode.reset()
        frame = await episode.step(gym.practice_action("read"))
        if frame.observation is None:
            raise RuntimeError("Could not read the practice inventory.")
        fruits = frame.observation["input"][-1]["output"].splitlines()
        random.Random(seed).shuffle(fruits)
        await page.set_content(PAGE.read_text())
        await page.evaluate("render", fruits)
        screen = await page.screenshot()
        if screenshot:
            screenshot.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with screenshot.open("xb") as file:
                file.write(screen)

        await submit(page, screen, mode)

        # Only the value saved by the form goes back to the independent Gym grader.
        saved = await page.locator("output").inner_text()
        if not saved.isdecimal():
            raise RuntimeError("The browser did not submit a count.")
        await episode.step(gym.practice_action("write", int(saved)))
        end = await episode.step(gym.practice_action("finish"))
        if end.reward is None:
            raise RuntimeError("The practice episode did not finish.")
        print(f"{mode} · submitted {saved} · reward {end.reward}")
        return end.reward


async def main(args: argparse.Namespace) -> None:
    async with (
        async_playwright() as driver,
        await driver.chromium.launch(
            channel="chrome", headless=not args.show, slow_mo=400 if args.show else 0
        ) as browser,
    ):
        page = await browser.new_page(
            offline=True, viewport=VIEWPORT, device_scale_factor=1
        )
        await play(page, args.mode, args.seed, args.screenshot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("click", "type"), default="click")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--screenshot", type=Path, help="Save the initial PNG")
    parser.add_argument(
        "--show", action="store_true", help="Watch the actions in Chrome"
    )
    asyncio.run(main(parser.parse_args()))

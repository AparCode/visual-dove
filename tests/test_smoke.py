"""Headless smoke tests for VisualDove.

Both scripts run their work at import time and write files next to
themselves, so each test copies the script into a temporary folder and
runs it there. The repository's own files are never modified.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 128, 96

# Wraps main.py so it exits cleanly after rendering a fixed number of frames.
RUN_FRAMES = """
import runpy, sys, pygame
frames = 0
_flip = pygame.display.flip
def counted_flip():
    global frames
    _flip()
    frames += 1
    if frames >= 30:
        print("rendered", frames, "frames")
        sys.exit(0)
pygame.display.flip = counted_flip
runpy.run_path("main.py", run_name="__main__")
"""


def headless_env():
    env = os.environ.copy()
    env["SDL_VIDEODRIVER"] = "dummy"
    env["SDL_AUDIODRIVER"] = "dummy"
    return env


def test_visualizer_renders_frames(tmp_path):
    shutil.copy(REPO / "main.py", tmp_path)
    shutil.copy(REPO / "rgbref.txt", tmp_path)

    # A short synthetic tone stands in for the song, so the test
    # doesn't depend on the demo audio files.
    (tmp_path / "musiclibrary").mkdir()
    sr = 22050
    t = np.arange(sr * 2) / sr
    sf.write(tmp_path / "musiclibrary" / "creamsodaredemo2.wav", 0.3 * np.sin(2 * np.pi * 440 * t), sr)

    result = subprocess.run(
        [sys.executable, "-c", RUN_FRAMES],
        cwd=tmp_path, env=headless_env(), capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "rendered 30 frames" in result.stdout


def read_triples(path):
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    return np.array(rows, dtype=int)


def test_committed_color_grid_shape():
    grid = read_triples(REPO / "rgbref.txt")
    assert grid.shape == (WIDTH * HEIGHT, 3)
    assert grid.min() >= 0 and grid.max() <= 255


def test_raytracer_writes_reference_image(tmp_path):
    shutil.copy(REPO / "raytracer.py", tmp_path)
    result = subprocess.run(
        [sys.executable, "raytracer.py"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr

    assert Image.open(tmp_path / "ref.png").size == (WIDTH, HEIGHT)
    grid = read_triples(tmp_path / "rgbref.txt")
    assert grid.shape == (WIDTH * HEIGHT, 3)

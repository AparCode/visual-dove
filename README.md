<p align="center">
    <img width="640" src="media/visualizer-frame.png" alt="VisualDove frame: a row of bright magenta frequency bars across the top half of a black window, with darker purple bars hanging below them" />
</p>

<p align="center">
    <a href="https://www.python.org/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=fff" /></a>
    <a href="https://www.pygame.org/"><img alt="Pygame" src="https://img.shields.io/badge/Pygame-2.6-2E8B57?style=for-the-badge" /></a>
    <a href="https://librosa.org/"><img alt="Librosa" src="https://img.shields.io/badge/Librosa-0.10-8E44AD?style=for-the-badge" /></a>
    <a href="https://github.com/AparCode/visual-dove/actions/workflows/tests.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/AparCode/visual-dove/tests.yml?branch=main&label=Tests&style=for-the-badge" /></a>
    <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-4CBB17?style=for-the-badge" /></a>
</p>

<p align="center">
    <a href="https://aparcode.github.io/visual-dove/">Project Report</a> ·
    <a href="visualdovedemo.mp4">Demo Video (50 s)</a> ·
    <a href="https://aparcode.github.io/aparfolio/">Portfolio</a>
</p>

# VisualDove

VisualDove is a music visualizer that turns a song into a row of moving frequency bars. It reads the song's spectrum with Librosa and draws the bars with Pygame, so they rise and fall with the music while it plays.

I built it on my own as my final project for CSCI 711 (Global Illumination) at RIT in spring 2025. I wanted to challenge myself to bring music into computer graphics, and I'd love to use VisualDove someday for the remixes and songs I make under my music alias, Illumidove.

The project has two parts: the visualizer itself, and a separate ray tracer I wrote to try to give the bars real lighting. The ray tracer works on its own, but I didn't finish connecting it to the visualizer. You can read the whole story in my [project report](https://aparcode.github.io/visual-dove/).

## Contents

- [In Action](#in-action)
- [Tech Stack](#tech-stack)
- [How It Works](#how-it-works)
- [Limitations](#limitations)
- [Installation](#installation)
- [How to Use](#how-to-use)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Future Work](#future-work)
- [Author](#author)
- [License](#license)

## In Action

Here's how VisualDove changed over the course of the project:

| Early Stage | Final Visualizer | Ray-Traced Color Grid |
|:---:|:---:|:---:|
| <img width="280" src="earlystage.jpg" alt="Early prototype: a purple sine-like waveform on a black background" /> | <img width="280" src="currentoutcome.png" alt="Final visualizer: magenta frequency bars with darker bars below them" /> | <img width="280" src="raytraced.png" alt="Ray-traced image: two purple rectangles with a few stray dark pixels" /> |
| A microphone and sine wave experiment with PyAudio | Frequency bars synced to a song | Two lit rectangles rendered by my ray tracer |

The banner at the top is a frame I captured from the current code in December 2026. For the real thing with sound, check out the [demo video](visualdovedemo.mp4), a screen recording from May 2025 of me running the visualizer.

## Tech Stack

- **Audio Analysis:** Librosa, NumPy
- **Graphics and Playback:** Pygame
- **Ray Tracing:** Python, NumPy, Pillow
- **Testing:** pytest, GitHub Actions

## How It Works

### The Visualizer (`main.py`)

```mermaid
flowchart LR
    W[("Song<br/>musiclibrary/*.wav")] --> L["Librosa<br/>load + STFT<br/>n_fft 8192, hop 512"]
    L --> S["Spectrogram<br/>in decibels"]
    W --> P["Pygame mixer<br/>playback"]
    P -->|current playback time| B["79 AudioBars<br/>100 to 7900 Hz"]
    S -->|"dB at (time, frequency)"| B
    B --> D["Pygame window<br/>1024 x 768"]
```

First, Librosa loads the whole song and runs a short-time Fourier transform on it, which gives me a spectrogram that I convert to decibels. Then, Pygame starts playing the song. On every frame, each of the 79 bars (one every 100 Hz from 100 to 7900 Hz) looks up how loud its frequency is at the current playback time and smoothly grows or shrinks toward that height. Under each bright bar, there's a darker bar that's meant to be its reflection.

### The Ray Tracer (`raytracer.py`)

```mermaid
flowchart LR
    SC["Scene<br/>4 triangles + 4 lights"] --> RT["raytracer.py<br/>Phong shading, shadows,<br/>reflection and transmission"]
    RT --> O1["ref.png<br/>128 x 96"]
    RT --> O2["rgbref.txt<br/>RGB color grid"]
    O2 -.->|"loaded by main.py,<br/>not used for bar colors yet"| V["Visualizer"]
```

My original plan was to light each bar with ray tracing, but ray tracing in Python was too slow to run every frame, and I didn't know how to color individual pixels inside Pygame's rectangles. So I took a different approach. The ray tracer renders two big rectangles (made of four triangles) ahead of time and saves the color of every pixel to `rgbref.txt`. The idea was for the visualizer to look up each bar's colors from that grid.

Some of the things the ray tracer implements are:

- **Ray-Triangle Intersection** - finds where each camera ray hits the scene.
- **Phong Shading** - ambient, diffuse and specular lighting.
- **Shadow Rays** - checks whether a point can see the light.
- **Reflection and Transmission** - recursive rays, up to a depth of 2.

## Limitations

- **The ray-traced lighting isn't connected yet.** `main.py` reads `rgbref.txt`, but the line that would color the bars from it is commented out, so the bars use two fixed colors.
- **The ray tracer has rendering artifacts.** A few pixels come out with very different colors from the rest, and the shading only uses the first of the four lights in the scene. There's no k-d tree yet, so it's slow for larger images.
- **The reflection bars aren't true mirrors.** The darker bars are sized from the bright bar's position rather than its exact height, which I marked in the code as something to fix later.
- **The song is hard-coded.** `main.py` always plays `musiclibrary/creamsodaredemo2.wav`, and there's no song picker or play/pause/stop controls. The program keeps running after the song ends until you close the window.
- **It needs NumPy 1.x.** With NumPy 2, the bar heights become a number type that Pygame refuses to draw, and the program crashes with `rect argument is invalid`. That's why `requirements.txt` pins NumPy 1.26.4, which means Python 3.12 or older.
- **No performance numbers.** I haven't measured frame rates or ray tracing times, so I don't make any claims about speed.

## Installation

First, clone the repository:

```bash
git clone https://github.com/AparCode/visual-dove.git
cd visual-dove
```

Then, create a virtual environment with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

Finally, install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Use

To start the visualizer, use this command from the repository folder:

```bash
python main.py
```

A 1024x768 window opens and the song starts playing. To stop, just close the window.

To play a different song, put a `.wav` file in `musiclibrary/` and change the `song` path in `main.py`.

To regenerate the ray-traced color grid, use this command:

```bash
python raytracer.py
```

> [!WARNING]
> `raytracer.py` overwrites `ref.png` and `rgbref.txt` in the repository folder. When I re-ran it in December 2026, 99 of the 12,288 pixels came out slightly different from the committed grid, so commit the new files only if you mean to replace them.

## Testing

The smoke tests run everything headless, so they work without a screen or speakers:

- **Visualizer** - runs `main.py` on a short synthetic tone and checks that it renders 30 frames without crashing.
- **Color Grid** - checks that the committed `rgbref.txt` has one RGB value for each of the 128 x 96 pixels.
- **Ray Tracer** - runs `raytracer.py` in a temporary folder and checks that it writes a 128 x 96 `ref.png` and a full color grid.

To run them, use these commands:

```bash
pip install -r requirements-dev.txt
pytest
```

The tests copy each script into a temporary folder first, so they never touch the files in the repository. GitHub Actions runs them on every push and pull request.

## Project Structure

```
visual-dove/
├── main.py                 # The music visualizer
├── raytracer.py            # Separate ray tracer that writes the color grid
├── rgbref.txt              # Ray-traced RGB color grid (128 x 96)
├── ref.png                 # Ray-traced reference image
├── musiclibrary/           # Demo songs
├── tests/test_smoke.py     # Headless smoke tests
├── index.html              # Project report (GitHub Pages)
├── media/                  # README banner
├── earlystage.jpg          # Report images
├── currentoutcome.png
├── raytraced.png
├── visualdovedemo.mp4      # Demo video
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## Future Work

These are the ideas from my report that I haven't built yet:

- Fix the ray tracer's lighting and reflections, and speed it up with a k-d tree.
- Render the color grid at the visualizer's full size and use it to light the bars.
- Add photon mapping, so the visualizer can really glow, and experiment with different wavelengths and colors.
- Try new shapes for the bars, like piles of spheres or particles.
- Let the user pick a song from the music library or upload one, and add play, pause and stop buttons.

## Author

- **Aparnaa Senthilnathan** - [@AparCode](https://github.com/AparCode)

## License

The code in this project is licensed under the MIT License. See [LICENSE](LICENSE) for details. The demo songs in `musiclibrary/` and the demo video aren't covered by the code license.

"""
make_video.py — Automated YouTube demo video for Agent6 EAG V3

Pipeline:
  1. Generate TTS narration segments with edge-tts
  2. Render coloured terminal output as video frames using PIL
  3. Assemble MP4 with moviepy (imageio-ffmpeg bundled)

Output: agent6_demo.mp4  (~50 s, 1280x720, 15 fps)
Usage:  python make_video.py
"""
from __future__ import annotations

import asyncio
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import edge_tts

# Force UTF-8 for Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Video config ──────────────────────────────────────────────────────────────
W, H   = 1280, 720
FPS    = 15
FS     = 17          # font size (px)
LH     = 25          # line height (px)
PX     = 52          # left padding
PY     = 38          # top padding
BG     = (13, 17, 23)

MAX_LINES = (H - PY * 2) // LH   # how many lines fit on screen

# ── Colour palette (RGB) ──────────────────────────────────────────────────────
C: dict[str, tuple[int, int, int]] = {
    "w":  (201, 209, 217),   # default body text
    "cb": (139, 233, 253),   # bright cyan — headers
    "cy": (86,  211, 255),   # cyan
    "gb": (80,  250, 123),   # bright green — answers
    "gr": (63,  185, 80),    # green — success
    "yw": (255, 210, 0),     # yellow — fallback warning
    "mg": (188, 140, 255),   # magenta — tool calls
    "bl": (88,  166, 255),   # blue — memory / artifacts
    "dm": (110, 118, 129),   # dim — secondary
    "wh": (255, 255, 255),   # bright white
}

# ── Narration (gap_before_seconds, text) ──────────────────────────────────────
NARRATION: list[tuple[float, str]] = [
    (0.0, "Welcome to Agent Six — a modular agentic system with a self-healing L-L-M fallback chain."),
    (1.0, "The pipeline has five stages: Memory, Perception, Decision, Action, and an Artifact Store."),
    (1.2, "We designed a three-tier fallback chain. Gemini Flash is primary. "
          "When quota runs out — Groq takes over instantly. No 50-second waits."),
    (1.2, "The agent connects to an MCP server with three tools: "
          "web search, Wikipedia, and a safe calculator."),
    (1.0, "First query: What is the square root of 256, multiplied by 3?"),
    (0.6, "Watch — Gemini Flash hits the quota limit. Instant switch to Groq. Zero waiting."),
    (1.0, "Groq picks the calculator. Square root of 256 is 16. Then 16 times 3..."),
    (0.8, "Answer: 48. Two clean tool calls. Zero crashes."),
    (1.5, "Second query: Who was Claude Shannon?"),
    (0.6, "Groq fetches Wikipedia. The article is large — the Action module saves it as an artifact automatically."),
    (1.0, "Final answer, synthesised by Groq: Claude Shannon — "
          "the Father of Information Theory, who laid the foundations of the digital age."),
    (1.5, "No waiting. No crashes. Just instant, intelligent failover. That is Agent Six."),
]

# ── Terminal script ───────────────────────────────────────────────────────────
# Each entry: (narration_index_when_section_starts, [(text, color_key), ...])
# Lines within a section are revealed progressively (one per ~0.18 s)

SECTIONS: list[tuple[int, list[tuple[str, str]]]] = [
    # 0 — Banner (narration 0)
    (0, [
        ("╔═══════════════════════════════════════════════════════════╗",  "cb"),
        ("║         EAG V3  *  Session 6  *  Agent6 Architecture Demo  ║",  "cb"),
        ("║     Memory  *  Perception  *  Decision  *  Action  *  Store  ║", "cb"),
        ("╚═══════════════════════════════════════════════════════════╝",  "cb"),
    ]),
    # 1 — Architecture (narration 1)
    (1, [
        ("",                                                              "w"),
        ("  [ARC]  Architecture Overview",                               "cb"),
        ("  " + "─"*58,                                                  "dm"),
        ("  User Query",                                                  "wh"),
        ("       |",                                                       "dm"),
        ("  [Memory]         <- Recalls relevant past facts",             "bl"),
        ("       |",                                                       "dm"),
        ("  [Perception]     <- Decomposes query into atomic Goals",      "cy"),
        ("       |",                                                       "dm"),
        ("  [Decision]       <- Selects: tool_call OR final_answer",      "mg"),
        ("       |",                                                       "dm"),
        ("  [Action]         <- Executes MCP tools (web/wiki/calc)",      "yw"),
        ("       |",                                                       "dm"),
        ("  [Answer]         <- Synthesised final response",              "gb"),
    ]),
    # 2 — Fallback chain (narration 2)
    (2, [
        ("",                                                              "w"),
        ("  [CHAIN]  LLM Fallback Chain",                                "cb"),
        ("  " + "─"*58,                                                  "dm"),
        ("  1st  o  gemini-2.0-flash      <- primary",                   "gb"),
        ("         |  (quota exhausted? -> instant switch, no waiting)", "dm"),
        ("  2nd  o  Groq llama-3.3-70b   <- first fallback",            "yw"),
        ("         |  (quota exhausted? -> switch again)",               "dm"),
        ("  3rd  o  gemini-1.5-flash-8b  <- final fallback (own quota)", "mg"),
    ]),
    # 3 — MCP server + tools (narration 3)
    (3, [
        ("",                                                              "w"),
        ("  [>>]  Starting MCP server...",                               "wh"),
        ("  [OK]  MCP Tools Registered",                                 "cb"),
        ("        web_search      - DuckDuckGo full-text search",        "wh"),
        ("        wikipedia_fetch - Full Wikipedia article fetcher",      "wh"),
        ("        calculator      - Safe AST-based math evaluator",       "wh"),
    ]),
    # 4 — Query 1 launch (narration 4)
    (4, [
        ("",                                                              "w"),
        ("=" * 60,                                                        "cy"),
        ("  QUERY 1",                                                     "cb"),
        ("=" * 60,                                                        "cy"),
        ('  [Q]  "What is the square root of 256 multiplied by 3?"',     "wh"),
        ("  [EYE] Perception: decomposing query into goals...",           "cy"),
    ]),
    # 5 — Fallback fires + tool call (narration 5)
    (5, [
        ("  [!!] [fallback-1] Gemini quota hit -> switching to Groq",    "yw"),
        ("       -> 2 goals: [goal_1] sqrt(256)  |  [goal_2] x 3",      "dm"),
        ("",                                                              "w"),
        ("  [>>] Goal [goal_1]: Calculate the square root of 256",       "cy"),
        ("  [!!] [fallback-1] Gemini quota hit -> switching to Groq",    "yw"),
        ('  [T]  calculator({"expression": "sqrt(256)"})',               "mg"),
        ("  [=]  Result: 16.0",                                          "dm"),
    ]),
    # 6 — Second tool call (narration 6)
    (6, [
        ("",                                                              "w"),
        ("  [>>] Goal [goal_2]: Multiply the result by 3",               "cy"),
        ('  [T]  calculator({"expression": "16.0 * 3"})',                "mg"),
        ("  [=]  Result: 48.0",                                          "dm"),
    ]),
    # 7 — Answer box Q1 (narration 7)
    (7, [
        ("  [OK] All goals completed!",                                   "gr"),
        ("  [*]  Synthesising final answer via Groq...",                  "mg"),
        ("",                                                              "w"),
        ("=" * 60,                                                        "gb"),
        ("  ANSWER:  sqrt(256) x 3  =  48.0",                           "gb"),
        ("=" * 60,                                                        "gb"),
    ]),
    # 8 — Query 2 launch (narration 8)
    (8, [
        ("",                                                              "w"),
        ("=" * 60,                                                        "cy"),
        ("  QUERY 2",                                                     "cb"),
        ("=" * 60,                                                        "cy"),
        ('  [Q]  "Who was Claude Shannon and what is he famous for?"',   "wh"),
        ("  [EYE] Perception: decomposing query into goals...",           "cy"),
        ("  [!!] [fallback-1] Gemini quota hit -> switching to Groq",    "yw"),
    ]),
    # 9 — Wikipedia + artifact (narration 9)
    (9, [
        ("       -> 2 goals identified: identity + contributions",        "dm"),
        ("  [>>] Goal [goal_1]: Fetch information about Claude Shannon",  "cy"),
        ('  [T]  wikipedia_fetch({"topic": "Claude Shannon"})',           "mg"),
        ("  [A]  Large result -> saved to artifact [e401726d8e27]",      "bl"),
        ("  [OK] [goal_1] answered after 1 tool step(s).",               "gr"),
        ("  [OK] [goal_2] answered from artifact context.",               "gr"),
    ]),
    # 10 — Answer box Q2 (narration 10)
    (10, [
        ("  [*]  Synthesising final answer via Groq...",                  "mg"),
        ("",                                                              "w"),
        ("=" * 60,                                                        "gb"),
        ("  ANSWER",                                                      "gb"),
        ("=" * 60,                                                        "gb"),
        ("  Claude Elwood Shannon was an American mathematician",         "gb"),
        ("  and electrical engineer, widely regarded as the",             "gb"),
        ('  "Father of Information Theory".',                             "gb"),
        ("",                                                              "w"),
        ("  His 1948 paper laid the foundations of the digital age,",     "gb"),
        ("  enabling modern computing, telecoms, and cryptography.",      "gb"),
        ("=" * 60,                                                        "gb"),
    ]),
    # 11 — Outro (narration 11)
    (11, [
        ("",                                                              "w"),
        ("=" * 60,                                                        "cy"),
        ("",                                                              "w"),
        ("  [END] Demo complete!",                                        "gb"),
        ("  Fallback: gemini-2.0-flash -> Groq -> gemini-1.5-flash-8b", "dm"),
        ("",                                                              "w"),
    ]),
]


# ── Font loading ──────────────────────────────────────────────────────────────

def load_font() -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",    # Consolas (Windows)
        r"C:\Windows\Fonts\cour.ttf",       # Courier New (fallback)
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",  # Linux
        "/System/Library/Fonts/Menlo.ttc",  # macOS
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, FS)
    print("  [warn] No monospace TTF found; using PIL default (quality reduced)")
    return ImageFont.load_default()


# ── Frame renderer ────────────────────────────────────────────────────────────

def render_frame(lines: list[tuple[str, str]], font: ImageFont.FreeTypeFont) -> np.ndarray:
    """Draw all visible lines onto a 1280x720 image and return as numpy array."""
    img  = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Keep only the last MAX_LINES (scroll effect)
    visible = lines[-MAX_LINES:]
    for i, (text, color_key) in enumerate(visible):
        x = PX
        y = PY + i * LH
        draw.text((x, y), text, font=font, fill=C.get(color_key, C["w"]))

    return np.array(img)


# ── TTS generation ────────────────────────────────────────────────────────────

async def generate_tts_segment(text: str, path: str, voice: str) -> None:
    communicate = edge_tts.Communicate(text, voice, rate="+5%", volume="+0%")
    await communicate.save(path)


async def generate_all_tts(tmp_dir: Path) -> list[str]:
    voice = "en-US-AndrewNeural"
    paths = []
    print(f"  Generating {len(NARRATION)} TTS segments with {voice}…")
    for i, (_, text) in enumerate(NARRATION):
        p = str(tmp_dir / f"seg_{i:02d}.mp3")
        await generate_tts_segment(text, p, voice)
        print(f"    [{i+1}/{len(NARRATION)}] done")
        paths.append(p)
    return paths


def get_audio_duration(path: str) -> float:
    """Get duration of an audio file in seconds."""
    from moviepy import AudioFileClip
    clip = AudioFileClip(path)
    d = clip.duration
    clip.close()
    return d


# ── Build timeline ────────────────────────────────────────────────────────────

def build_timeline(seg_paths: list[str]) -> tuple[list[float], list[float], float]:
    """
    Calculate the start time of each narration segment and each terminal section.

    Returns:
        narr_starts  : start time (sec) of each narration segment
        sec_starts   : start time (sec) of each terminal SECTION
        total_dur    : total video duration (sec)
    """
    narr_starts: list[float] = []
    t = 0.0
    durations: list[float] = []

    for i, (gap, _) in enumerate(NARRATION):
        t += gap
        narr_starts.append(t)
        d = get_audio_duration(seg_paths[i])
        durations.append(d)
        t += d

    total_dur = t + 1.5  # 1.5 s tail

    # Each terminal section starts when its mapped narration starts
    sec_starts: list[float] = []
    for narr_idx, _ in SECTIONS:
        sec_starts.append(narr_starts[narr_idx])

    return narr_starts, sec_starts, total_dur


# ── Frame sequence builder ────────────────────────────────────────────────────

def build_frames(
    sec_starts: list[float],
    total_dur: float,
    font: ImageFont.FreeTypeFont,
) -> list[np.ndarray]:
    """Generate all video frames."""
    n_frames = math.ceil(total_dur * FPS)

    # Flatten all lines with their reveal time
    # Lines within a section are revealed at 0.18 s intervals
    timed_lines: list[tuple[float, str, str]] = []  # (reveal_t, text, color)
    REVEAL_INTERVAL = 0.18

    for sec_i, (narr_idx, lines) in enumerate(SECTIONS):
        t0 = sec_starts[sec_i]
        for j, (text, color) in enumerate(lines):
            timed_lines.append((t0 + j * REVEAL_INTERVAL, text, color))

    frames: list[np.ndarray] = []
    print(f"  Rendering {n_frames} frames at {FPS} fps…")

    for fi in range(n_frames):
        t = fi / FPS
        visible = [(txt, clr) for (rt, txt, clr) in timed_lines if rt <= t]
        frames.append(render_frame(visible, font))

        if fi % 75 == 0:
            pct = int(fi / n_frames * 100)
            bar = "#" * (pct // 5) + "." * (20 - pct // 5)
            print(f"    [{bar}] {pct}%", end="\r")

    print(f"    [{'#'*20}] 100%  ({n_frames} frames)")
    return frames


# ── Audio assembly ────────────────────────────────────────────────────────────

def build_audio(
    seg_paths: list[str],
    narr_starts: list[float],
    total_dur: float,
    out_path: str,
) -> None:
    """Concatenate narration segments with silence gaps into one audio file."""
    from moviepy import AudioFileClip, CompositeAudioClip

    clips = []
    for i, path in enumerate(seg_paths):
        clip = AudioFileClip(path).with_start(narr_starts[i])
        clips.append(clip)

    combined = CompositeAudioClip(clips).with_duration(total_dur)
    combined.write_audiofile(out_path, fps=44100, logger=None)
    print(f"  Audio written → {out_path}")


# ── Final assembly ────────────────────────────────────────────────────────────

def assemble_video(
    frames: list[np.ndarray],
    audio_path: str,
    out_path: str,
    total_dur: float,
) -> None:
    from moviepy import ImageSequenceClip, AudioFileClip

    print(f"  Assembling final video → {out_path}")
    video_clip = ImageSequenceClip(frames, fps=FPS)
    audio_clip = AudioFileClip(audio_path).with_duration(total_dur)
    final = video_clip.with_audio(audio_clip)
    final.write_videofile(
        out_path,
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        preset="fast",
        logger=None,
    )
    print(f"  Done! Video saved to: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

async def main() -> None:
    out_dir = Path(__file__).parent
    tmp_dir = out_dir / "_video_tmp"
    tmp_dir.mkdir(exist_ok=True)

    out_mp4   = str(out_dir / "agent6_demo.mp4")
    audio_wav = str(tmp_dir / "narration.wav")

    print("\n╔══════════════════════════════════════════════════╗")
    print("║  Agent6 Demo Video Generator                     ║")
    print("╚══════════════════════════════════════════════════╝\n")

    # Step 1 — TTS
    print("[1/4] Generating TTS narration…")
    seg_paths = await generate_all_tts(tmp_dir)

    # Step 2 — Timeline
    print("\n[2/4] Building timeline…")
    narr_starts, sec_starts, total_dur = build_timeline(seg_paths)
    print(f"  Total video duration: {total_dur:.1f} s")
    for i, t in enumerate(narr_starts):
        print(f"  Narration [{i:2d}] @ {t:5.1f}s")

    # Step 3 — Frames
    print("\n[3/4] Rendering terminal frames…")
    font   = load_font()
    frames = build_frames(sec_starts, total_dur, font)

    # Step 4 — Audio
    print("\n[4/4] Assembling audio + video…")
    build_audio(seg_paths, narr_starts, total_dur, audio_wav)
    assemble_video(frames, audio_wav, out_mp4, total_dur)

    # Cleanup tmp
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n  ✅  agent6_demo.mp4 is ready!")
    print(f"  📁  {out_mp4}\n")


if __name__ == "__main__":
    asyncio.run(main())

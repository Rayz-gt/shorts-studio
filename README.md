# shorts-studio

Autonomous pipeline for the "Small Town, Big Mess" toy-diorama comedy shorts.
Everything runs headless on GitHub Actions with free tools:

- `pipeline/tts.py` - Piper neural TTS (offline) speaks the episode script, adds sound effects, writes timings
- `pipeline/scene.py` - Blender (as the `bpy` Python module) builds the diorama and renders frames with Cycles on CPU
- `pipeline/captions.py` + `pipeline/assemble.sh` - word-pop captions and the final 1080x1920 MP4 via ffmpeg
- `episodes/*.json` - one file per episode (lines, speakers, story beats)

`.github/workflows/test-clip.yml` renders one episode (run it from the Actions tab). The MP4 lands
on the `renders` branch and as a run artifact. Nothing is uploaded to any social platform yet.

Font: Luckiest Guy (Apache 2.0, see assets/fonts/LICENSE.txt).

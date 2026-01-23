# Chiluka 🦜

**Chiluka** (చిలుక - Telugu for "parrot") is a self-contained TTS (Text-to-Speech) inference package based on StyleTTS2.

## Features

- 🚀 Simple, clean API for TTS synthesis
- 📦 **Fully self-contained** - all models bundled in the package
- 🎙️ Style transfer from reference audio
- 🌍 Multi-language support via phonemizer
- 🔧 No external dependencies on other repos

## Installation

### From Source (Recommended)

```bash
git clone https://github.com/yourusername/chiluka.git
cd chiluka
pip install -e .
```

**Note:** This repo uses Git LFS for large model files. Make sure to install Git LFS first:

```bash
# Ubuntu/Debian
sudo apt-get install git-lfs
git lfs install

# macOS
brew install git-lfs
git lfs install

# Then clone
git lfs clone https://github.com/yourusername/chiluka.git
```

### Install espeak-ng (Required for phonemization)

**Ubuntu/Debian:**
```bash
sudo apt-get install espeak-ng
```

**macOS:**
```bash
brew install espeak-ng
```

## Quick Start

```python
from chiluka import Chiluka

# Initialize - uses bundled models automatically!
tts = Chiluka()

# Synthesize speech
wav = tts.synthesize(
    text="Hello, this is Chiluka speaking!",
    reference_audio="path/to/reference.wav",
    language="en"
)

# Save to file
tts.save_wav(wav, "output.wav")
```

### Telugu Example

```python
from chiluka import Chiluka

tts = Chiluka()

wav = tts.synthesize(
    text="నమస్కారం, నేను చిలుక మాట్లాడుతున్నాను",
    reference_audio="path/to/telugu_reference.wav",
    language="te"  # Telugu
)

tts.save_wav(wav, "telugu_output.wav")
```

## Package Structure

```
chiluka/
├── chiluka/
│   ├── __init__.py
│   ├── inference.py          # Main Chiluka API
│   ├── text_utils.py
│   ├── utils.py
│   ├── configs/
│   │   └── config_ft.yml     # Model configuration
│   ├── checkpoints/
│   │   └── *.pth             # Trained model checkpoint
│   ├── pretrained/
│   │   ├── ASR/              # Text aligner model
│   │   ├── JDC/              # Pitch extractor model
│   │   └── PLBERT/           # PL-BERT model
│   └── models/
│       ├── core.py
│       ├── hifigan.py
│       └── diffusion/
├── examples/
│   ├── basic_synthesis.py
│   └── telugu_synthesis.py
├── setup.py
├── pyproject.toml
└── README.md
```

## API Reference

### Chiluka Class

```python
tts = Chiluka(
    config_path=None,      # Optional: custom config file
    checkpoint_path=None,  # Optional: custom checkpoint
    pretrained_dir=None,   # Optional: custom pretrained models
    device=None            # Optional: 'cuda' or 'cpu'
)
```

### synthesize()

```python
wav = tts.synthesize(
    text="Hello world",           # Text to synthesize
    reference_audio="ref.wav",    # Reference audio for style
    language="en",                # Language code ('en', 'te', 'hi', etc.)
    alpha=0.3,                    # Acoustic style mixing (0-1)
    beta=0.7,                     # Prosodic style mixing (0-1)
    diffusion_steps=5,            # Diffusion sampling steps
    embedding_scale=1.0,          # Classifier-free guidance scale
    sr=24000                      # Sample rate
)
```

### Other Methods

```python
# Save audio to file
tts.save_wav(wav, "output.wav", sr=24000)

# Play audio (requires pyaudio)
tts.play(wav, sr=24000)

# Get style embedding from audio
style = tts.compute_style("reference.wav", sr=24000)
```

## Synthesis Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | 0.3 | Acoustic style mixing (0=reference only, 1=predicted only) |
| `beta` | 0.7 | Prosodic style mixing (0=reference only, 1=predicted only) |
| `diffusion_steps` | 5 | Number of diffusion sampling steps (more = better quality, slower) |
| `embedding_scale` | 1.0 | Classifier-free guidance scale |

## Supported Languages

Uses [phonemizer](https://github.com/bootphon/phonemizer) with espeak-ng. Common languages:

| Language | Code |
|----------|------|
| English (US) | `en-us` |
| English (UK) | `en-gb` |
| Telugu | `te` |
| Hindi | `hi` |
| Tamil | `ta` |
| Kannada | `kn` |

See espeak-ng documentation for full list.

## Requirements

- Python >= 3.8
- PyTorch >= 1.13.0
- CUDA (recommended for faster inference)
- espeak-ng

## Training Your Own Model

This package is for **inference only**. To train your own model, use the original [StyleTTS2](https://github.com/yl4579/StyleTTS2) repository.

After training, copy your checkpoint to `chiluka/checkpoints/` and update the config if needed.

## Credits

Based on [StyleTTS2](https://github.com/yl4579/StyleTTS2) by Yinghao Aaron Li et al.

## License

MIT License

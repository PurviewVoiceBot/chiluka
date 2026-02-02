# Chiluka

**Chiluka** (చిలుక - Telugu for "parrot") is a self-contained TTS (Text-to-Speech) inference package based on StyleTTS2.

## Features

- Simple, clean API for TTS synthesis
- Style transfer from reference audio
- Multi-language support via phonemizer
- **Multiple models** - Hindi-English and Telugu
- **Multiple ways to load** - HuggingFace Hub, PyTorch Hub, pip install

## Available Models

| Model | Name | Languages | Speakers | Description |
|-------|------|-----------|----------|-------------|
| Hindi-English (default) | `hindi_english` | Hindi, English | 5 | Multi-speaker Hindi + English TTS |
| Telugu | `telugu` | Telugu, English | 1 | Single-speaker Telugu + English TTS |

## Installation

### Option 1: pip install

```bash
pip install chiluka
```

### Option 2: Install from GitHub

```bash
pip install git+https://github.com/PurviewVoiceBot/chiluka.git
```

### Option 3: From Source

```bash
git clone https://github.com/PurviewVoiceBot/chiluka.git
cd chiluka
pip install -e .
```

### System Dependency: espeak-ng (Required)

```bash
# Ubuntu/Debian
sudo apt-get install espeak-ng

# macOS
brew install espeak-ng
```

## Quick Start

### HuggingFace Hub (Recommended)

Model weights download automatically on first use. No cloning needed.

```python
from chiluka import Chiluka

# Load Hindi-English model (default)
tts = Chiluka.from_pretrained()

# Synthesize speech
wav = tts.synthesize(
    text="Hello, this is Chiluka speaking!",
    reference_audio="path/to/reference.wav",
    language="en"
)

# Save to file
tts.save_wav(wav, "output.wav")
```

### Load a Specific Model

```python
from chiluka import Chiluka

# Hindi-English (default)
tts = Chiluka.from_pretrained(model="hindi_english")

# Telugu
tts = Chiluka.from_pretrained(model="telugu")
```

### PyTorch Hub

```python
import torch

# Hindi-English (default)
tts = torch.hub.load('Seemanth/chiluka', 'chiluka')

# Telugu
tts = torch.hub.load('Seemanth/chiluka', 'chiluka_telugu')

# Synthesize
wav = tts.synthesize(
    text="Hello from PyTorch Hub!",
    reference_audio="reference.wav",
    language="en"
)
```

### Local Weights (if you cloned with Git LFS)

```python
from chiluka import Chiluka

tts = Chiluka()  # uses bundled weights from cloned repo
```

## Examples

### Hindi Synthesis

```python
from chiluka import Chiluka

tts = Chiluka.from_pretrained(model="hindi_english")

wav = tts.synthesize(
    text="नमस्ते, मैं चिलुका बोल रहा हूं",
    reference_audio="hindi_reference.wav",
    language="hi"
)
tts.save_wav(wav, "hindi_output.wav")
```

### English Synthesis

```python
wav = tts.synthesize(
    text="Hello, I am Chiluka, a text to speech system.",
    reference_audio="english_reference.wav",
    language="en"
)
tts.save_wav(wav, "english_output.wav")
```

### Telugu Synthesis

```python
from chiluka import Chiluka

tts = Chiluka.from_pretrained(model="telugu")

wav = tts.synthesize(
    text="నమస్కారం, నేను చిలుక మాట్లాడుతున్నాను",
    reference_audio="telugu_reference.wav",
    language="te"
)
tts.save_wav(wav, "telugu_output.wav")
```

### List Available Models

```python
from chiluka import list_models

models = list_models()
for name, info in models.items():
    print(f"{name}: {info['description']} ({', '.join(info['languages'])})")
```

## API Reference

### Loading the Model

```python
# Auto-download from HuggingFace (recommended)
tts = Chiluka.from_pretrained()                              # Hindi-English (default)
tts = Chiluka.from_pretrained(model="telugu")                # Telugu
tts = Chiluka.from_pretrained(model="hindi_english")         # Hindi-English (explicit)

# With options
tts = Chiluka.from_pretrained(
    model="hindi_english",          # Model variant
    repo_id="Seemanth/chiluka-tts", # HuggingFace repo
    device="cuda",                  # or "cpu"
    force_download=False,           # Re-download even if cached
    token="hf_xxx"                  # For private repos
)

# Local weights
tts = Chiluka(
    config_path="path/to/config.yml",
    checkpoint_path="path/to/model.pth",
    pretrained_dir="path/to/pretrained/",
    device="cuda"
)
```

### synthesize()

```python
wav = tts.synthesize(
    text="Hello world",           # Text to synthesize
    reference_audio="ref.wav",    # Reference audio for style
    language="en",                # Language code
    alpha=0.3,                    # Acoustic style mixing (0-1)
    beta=0.7,                     # Prosodic style mixing (0-1)
    diffusion_steps=5,            # Quality vs speed tradeoff
    embedding_scale=1.0,          # Classifier-free guidance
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
| `diffusion_steps` | 5 | Diffusion sampling steps (more = better quality, slower) |
| `embedding_scale` | 1.0 | Classifier-free guidance scale |

## Supported Languages

Uses [phonemizer](https://github.com/bootphon/phonemizer) with espeak-ng:

| Language | Code | Available In |
|----------|------|-------------|
| English (US) | `en-us` | All models |
| English (UK) | `en-gb` | All models |
| Hindi | `hi` | `hindi_english` |
| Telugu | `te` | `telugu` |
| Tamil | `ta` | With fine-tuning |
| Kannada | `kn` | With fine-tuning |

## Hub Utilities

```python
from chiluka import list_models, clear_cache, push_to_hub, get_cache_dir

# List available models
list_models()

# Clear cache
clear_cache()                           # Clear all
clear_cache("Seemanth/chiluka-tts")     # Clear specific repo

# Push your own model to HuggingFace
push_to_hub(
    local_dir="./my-model",
    repo_id="myusername/my-chiluka-model",
    token="hf_your_token"
)

# Check cache location
print(get_cache_dir())  # ~/.cache/chiluka
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `CHILUKA_CACHE` | Custom cache directory (default: `~/.cache/chiluka`) |
| `HF_TOKEN` | HuggingFace API token for private repos |

## Requirements

- Python >= 3.8
- PyTorch >= 1.13.0
- CUDA (recommended for faster inference)
- espeak-ng

## Package Structure

```
chiluka/
├── chiluka/
│   ├── __init__.py
│   ├── inference.py              # Main Chiluka API
│   ├── hub.py                    # Hub download + model registry
│   ├── text_utils.py
│   ├── utils.py
│   ├── configs/
│   │   ├── config_ft.yml         # Telugu model config
│   │   └── config_hindi_english.yml  # Hindi-English model config
│   ├── checkpoints/
│   │   ├── epoch_2nd_00017.pth   # Telugu checkpoint
│   │   └── epoch_2nd_00029.pth   # Hindi-English checkpoint
│   ├── pretrained/               # Shared pretrained sub-models
│   │   ├── ASR/
│   │   ├── JDC/
│   │   └── PLBERT/
│   └── models/
├── hubconf.py                    # PyTorch Hub config
├── examples/
│   ├── basic_synthesis.py
│   ├── telugu_synthesis.py
│   ├── huggingface_example.py
│   ├── torchhub_example.py
│   └── pip_example.py
├── setup.py
└── README.md
```

## Training Your Own Model

This package is for **inference only**. To train your own model, use the original [StyleTTS2](https://github.com/yl4579/StyleTTS2) repository.

After training:
1. Copy your checkpoint and config to a directory
2. Push to HuggingFace Hub using `push_to_hub()`
3. Load with `Chiluka.from_pretrained("your-repo")`

## Credits

Based on [StyleTTS2](https://github.com/yl4579/StyleTTS2) by Yinghao Aaron Li et al.

## License

MIT License

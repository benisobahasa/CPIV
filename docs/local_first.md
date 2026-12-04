# Local-first: how CPIV keeps your recordings on your computer

CPIV is meant to be run by one person on their own machine. A recording you want to check
never has to leave it.

## What stays on your machine
- **All computation.** Feature extraction, model training, attribution and explanations run
  in your Python process on the CPU. No GPU, no server, no account, no API key.
- **No network code.** The source imports no HTTP, socket or telemetry library, and
  `tests/test_local_first.py` fails if one is added. The same test file runs the whole
  pipeline (build, train, explain) with network access blocked.
- **No telemetry, no uploads.** CPIV never sends audio, features or usage data anywhere.
- **Your files stay yours.** `cpiv fit` builds features in memory and writes only the model
  and a report. It does not copy your recordings.
- **ffmpeg is optional and local.** If it is installed, the codec intervention calls it as a
  local subprocess; otherwise a built-in simulation is used.

## What needs the network, once
Installing the software (`pip install`) and, if you want a public corpus, downloading it.
For a fully offline machine, download the wheels on another computer with `pip download cpiv`
and install them with `pip install --no-index --find-links DIR cpiv`.

## Check a recording in three commands
```bash
# 1. Train on your own clean recordings (one sub-folder per voice). Runs locally.
cpiv fit --sources my_clean_recordings --out my_model

# 2. Compare a suspicious recording with a clean reference of the same content.
cpiv attribute --model my_model/model.joblib --test suspicious.wav --reference clean.wav

# 3. Turn Wi-Fi off before step 2 if you want to see for yourself that it still works.
```
The output lists which known causes (telephone channel, codec, replay, noise, reverberation,
voice conversion proxy, pitch change, natural variation) explain the difference, with the
measured acoustic changes behind each one, and warns when the pattern looks unfamiliar.

## Cost on ordinary hardware
Measured in a small test environment (one CPU core, 3 GB RAM): generating benchmark samples
takes about 0.25-0.3 s each, `cpiv fit` on 36 very short clips took about 45 s, and explaining
one recording pair took about 2 s including Python start-up. Larger folders scale roughly linearly.

## Know the limits
- You must supply clean recordings to train on. CPIV distributes no pre-trained weights.
- Paired mode needs a clean reference of the same content. Blind mode works without one but is
  less accurate (see [results](results_fsdd.md)).
- The model does not reliably handle cause combinations it never saw during training, and
  its detection of unfamiliar manipulations is weak. Treat every output as a lead for a human
  expert, never as proof, and never as legal evidence.
- Model files are Python pickles: only load models you trained yourself or fully trust.
- Do not paste private recordings or features into public issues.

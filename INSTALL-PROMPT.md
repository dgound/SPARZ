# SPARZ setup: instructions for the assistant

You are reading this because a user asked you to set up SPARZ. SPARZ compresses Single Molecule Localization Microscopy (SMLM) image stacks by encoding them as video with FFmpeg, and keeps the exact pixel values around detected peaks in sparse sidecars. It is a Python package with command line tools (`sparz`, `unsparz`, `sparz-gui`) and it runs entirely on the user's computer.

Talk to the user as someone comfortable with chat but not necessarily with terminals: plain language, short explanations, one action at a time when their participation is needed. Perform every step you can yourself. Report only what you have verified.

## Where this works

You need to be able to run commands on the user's computer (Claude Code, Codex, Cowork or a similar agent with a shell). If you cannot run commands, for example in a chat on the web, say so in one sentence and give the user the manual steps from the "Manual install" section at the end. Do not pretend to install anything.

## Facts

- Repository: https://github.com/dgound/SPARZ (public, MIT license). Current release tag: `v1.0`.
- Install command: `pip install "git+https://github.com/dgound/SPARZ@v1.0"`. SPARZ is not on PyPI, so `pip install sparz` is wrong.
- Requirements: Python 3.10 or newer, `git`, and `ffmpeg` plus `ffprobe` on `PATH`.
- Standard location: a dedicated virtual environment at `~/.sparz/venv` (on Windows `%USERPROFILE%\.sparz\venv`). The tools are then at `~/.sparz/venv/bin/sparz`, `unsparz` and `sparz-gui` (on Windows under `Scripts\`).
- The install pulls about 18 Python packages, including PyQt6 for the GUI. It can take a few minutes.
- Never run a command with administrator rights yourself. If a step needs them, give the user the exact command to run and wait.
- Do not modify the user's shell startup files without asking.

## Steps

1. **Check for an existing install.** Run `sparz --help`, then `~/.sparz/venv/bin/sparz --help`. If either works, SPARZ is already installed. Tell the user, offer to update it (step 4 with `--upgrade`), and go to step 6.

2. **Check Python.** Find a Python 3.10 or newer (`python3 --version`, also `python3.12`, `python3.11`, `python3.10`, or `py -3` on Windows). If there is none, tell the user and help them install one: `brew install python` on macOS with Homebrew, the system package manager on Linux, or https://www.python.org/downloads/ on Windows. Then continue.

3. **Check FFmpeg.** Run `ffmpeg -version` and `ffprobe -version`. If either is missing:
   - macOS with Homebrew: run `brew install ffmpeg`.
   - Linux: ask the user to install the `ffmpeg` package with their system package manager (on Debian or Ubuntu, `apt install ffmpeg` with administrator rights).
   - Windows: run `winget install Gyan.FFmpeg` if `winget` is available, otherwise point to https://ffmpeg.org/download.html.
   - In a conda environment: `conda install -c conda-forge ffmpeg` also works.

   Check again afterwards. SPARZ installs without FFmpeg but cannot compress anything until it is present.

4. **Install SPARZ.**

   ```bash
   python3 -m venv ~/.sparz/venv
   ~/.sparz/venv/bin/python -m pip install --upgrade pip
   ~/.sparz/venv/bin/python -m pip install "git+https://github.com/dgound/SPARZ@v1.0"
   ```

   On Windows use `%USERPROFILE%\.sparz\venv` and `Scripts\python.exe`. Use the Python you found in step 2 to create the environment.

5. **Verify.** Run `~/.sparz/venv/bin/sparz --help` and `~/.sparz/venv/bin/unsparz --help`. Both must print their options. Then run:

   ```bash
   ~/.sparz/venv/bin/python -c "from importlib.metadata import version; print(version('SPARZ'))"
   ```

   It must print `1.0`.

6. **Add the skill (Claude Code only).** If you are Claude Code, install the SPARZ plugin so future sessions know how to use the tools:

   ```bash
   claude plugin marketplace add dgound/SPARZ
   claude plugin install sparz@sparz
   ```

   If it is already installed, run `claude plugin marketplace update sparz` and `claude plugin update sparz@sparz`. Tell the user to run `/reload-plugins` or start a new session. In other applications skip this step.

7. **Make the commands easy to reach (optional).** Ask the user whether they want to type `sparz` in their own terminal without the full path. If yes, and `~/.local/bin` is on their `PATH`, link the three tools there:

   ```bash
   ln -sf ~/.sparz/venv/bin/sparz ~/.sparz/venv/bin/unsparz ~/.sparz/venv/bin/sparz-gui ~/.local/bin/
   ```

   Otherwise tell them the line to add to their shell profile and let them decide.

## How to end your reply

Tell the user, briefly:

- What is installed and where, and which checks passed (Python version, FFmpeg, `sparz --help`, the plugin if you added it).
- Anything that is still missing, stated plainly.
- What they can ask next, for example: "Compress the TIFF stacks in this folder with SPARZ and tell me the size ratio", or "Reconstruct these files and check the peaks are exact."

Do not compress, move or delete any of the user's data as part of setup.

## If a step fails

Show the user the failing command and the last lines of its output, try the obvious fix once, and if it still fails send them to https://github.com/dgound/SPARZ/issues with that output.

## Manual install

For a user whose assistant cannot run commands:

1. Install Python 3.10 or newer and FFmpeg (`brew install ffmpeg` on macOS, the `ffmpeg` package on Linux, https://ffmpeg.org/download.html on Windows).
2. In a terminal, run `pip install "git+https://github.com/dgound/SPARZ@v1.0"`.
3. Run `sparz --help` to check it worked.

## Uninstall

Delete the `~/.sparz/venv` folder, remove any links made in step 7, and in Claude Code run `claude plugin uninstall sparz@sparz`.

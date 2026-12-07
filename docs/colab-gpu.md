# Running a notebook on a Colab GPU from VS Code

Every notebook runs on a laptop CPU with `maia3-5m`. A GPU helps in two cases: the notebooks that train a dictionary (4 to 9), and anything on `maia3-23m` or `maia3-79m`.

The Google Colab extension for VS Code lets you keep editing the notebook locally while its cells run on a Colab GPU.

## What runs where

This is the part that causes confusion, so read it once.

| | Where it comes from |
| --- | --- |
| The notebook's cells | Your local file, as it is in the editor. Edits run straight away, saved or not. |
| The `maia3_interp` package | A clone of this repo's `main` branch from GitHub, made by the notebook's first cell. |
| Model weights | Downloaded from Hugging Face on the runtime. |
| Cached positions and trained dictionaries | The runtime's disk, under `data/tutorial/`. |

So a change to a notebook cell needs no commit, and a change to `maia3_interp/` reaches Colab only after you push it to `main` and re-clone (see [Troubleshooting](#troubleshooting)).

## One-time setup

1. **Install the extension.** In VS Code's Extensions view (Cmd+Shift+X), install **Google Colab**, published by Google. Its telemetry follows VS Code's `telemetry.telemetryLevel` setting.

## Each session

1. **Connect to a GPU.** Open the notebook, click the kernel picker at the top right, then **Select Another Kernel…** → **Colab** → **New Colab Server**, and pick a GPU. A T4 is plenty for the 5M and 23M models; the 79M model is more comfortable on an L4.

   ![Kernel picker open on a notebook, showing the Colab Python kernel and "Select Another Kernel…"](images/vscode-kernel-picker.png)

2. **Run the cells in order.** The first cell clones the repo and installs `maia3` and `chessformer_lens`; the next ones download the checkpoint. A new server starts empty, so all of this is redone each time.
3. **Download what you want to keep.** Trained dictionaries are wiped with the server. To skip the training next time, download `data/tutorial/` from the Colab server's file explorer in VS Code.
4. **Remove the server when you are done.** See the next section.

## Stopping billing

Colab charges compute units for as long as a runtime is assigned, even when it is idle. Closing VS Code or the notebook does not necessarily release it.

- Open the **Colab** panel in VS Code's sidebar. Each running server is listed (for example "Colab CPU" or "Colab GPU T4") with its resources.
- Remove every server you are not using from that panel, or run the Colab remove-server command from the Command Palette.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Nothing runs, not even `print('hi')`, and Restart is greyed out | The notebook has lost its kernel. Run **Developer: Reload Window** from the Command Palette, then reselect the kernel via **Select Another Kernel… → Colab** and pick a server. |
| Two identical "Python 3 (ipykernel) (Colab)" kernels are listed | There is one per server and they cannot be told apart. Remove the server you do not want from the Colab panel first. |
| `ModuleNotFoundError: maia3` or `maia3_interp` | The first cell did not run on this server. Run it, then every cell above the one you need. |
| A change to `maia3_interp/` has no effect | The runtime still has its old clone. Push to `main`, then start a new server. The first cell does not pull when the clone already exists. |

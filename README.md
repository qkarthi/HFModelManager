# HFM: Hugging Face model manager

A small web app that runs on your own computer. Use it to:

- search Hugging Face and download models, or only the files you need
- see the models you already have
- run MLX models and chat with them (Apple silicon Macs only)

## Requirements

- Python 3 (developed and tested on 3.15)
- Internet access for searching and downloading
- Enough disk space: models range from under 1 GB to hundreds of GB
- To run models: a Mac with Apple silicon, and enough memory. The app refuses models
  larger than 75% of the computer's memory.
- Optional: a free Hugging Face account, for a higher request limit and for gated models

## Install

From the project folder:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To run MLX models as well, install MLX in its own environment:

```sh
python3 -m venv .venv-mlx
.venv-mlx/bin/pip install mlx-lm
```

Optional: log in to Hugging Face with a **Read** token from
https://huggingface.co/settings/tokens:

```sh
.venv/bin/hf auth login
```

## Start

```sh
.venv/bin/python app.py
```

Open http://127.0.0.1:5001. Press Ctrl+C in the terminal to stop the app; this also stops
any running model.

## Find and download models

1. Choose a source in **Models from**, and filter by name, tags or base model.
2. Sort with the **Sort by** menu, or click a column header. Click again to reverse it.
   Size sorting covers only the models listed on the page.
3. Press **Download**, tick the files you want, and confirm.

Good to know:

- The far-right **Download** button gets the model named on the left. The one in the
  **MLX version** column gets only the MLX model, which is a separate repo.
- GGUF repos often hold many versions, and you usually need only one.
- For other models, keep small files such as `config.json` and `tokenizer.json`: the model
  needs them to run.
- For gated models, accept the terms on the model's Hugging Face page and log in first.
- Press ☆ to save a favourite. Favourites are stored in `favorites.json`.

Each model is saved in its own subfolder, such as `models/org--model`.

### Choose where models are saved

Press **Change folder** above the local models table, then open a folder or create a new
one. The choice is remembered in `settings.json`.

- Models you already have are not moved. Switch back to their folder to see them again.
- The folder cannot be changed during a download, and cannot be your whole home folder.
- If the folder is missing when the app starts, such as on a disk that is not connected,
  the default `models` folder is used.
- The table lists only files and folders that look like models.

### Your shortlist

`fav_list.json` holds the words used by **My list**. Every word needs double quotes, with a
comma between words:

```json
["qwen", "kimi", "gemma"]
```

Reload the page after changing it.

## Run a model and chat

Press **Run** next to a downloaded MLX model. The chat page opens and shows "Ready" once the
model has loaded. One model runs at a time, and chats are not saved.

While a model is running, other apps can use its OpenAI-style API:

- Base URL: `http://127.0.0.1:8080/v1`
- Model: `default_model`
- API key: any text

## Settings

Set these environment variables before starting the app, for example
`PORT=5002 .venv/bin/python app.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `5001` | Port for this app |
| `MLX_PORT` | `8080` | Port for the running model |
| `MODELS_DIR` | `models` | Default folder for models. If set, it is used at startup instead of the folder chosen on the page |
| `SETTINGS_FILE` | `settings.json` | Remembers the chosen folder |
| `LIST_FILE` | `fav_list.json` | Your shortlist |
| `FAVORITES_FILE` | `favorites.json` | Your favourites |
| `MLX_SERVER` | `.venv-mlx/bin/mlx_lm.server` | MLX server program |
| `HF_TOKEN` | not set | Hugging Face token, instead of `hf auth login` |

## Problems

| Message or symptom | What to do |
| --- | --- |
| Request limit reached | Wait for the time shown, or log in for a higher limit |
| Not enough disk space | Choose fewer files, or free up space |
| MLX is not installed | Create `.venv-mlx` as shown under Install |
| Port 8080 is used by another program | Stop that program, or set `MLX_PORT` |
| `fav_list.json` is not valid JSON | Check the quotes and commas |
| The model could not run | Read `models/.mlx-server.log`. Speech, image and embedding models may not work |
| No **Run** button | Only fully downloaded MLX models have one |

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/models` | Local models |
| GET | `/api/search` | Search Hugging Face |
| GET | `/api/extras?repo_ids=org/a,org/b` | Size in bytes and MLX version, for up to 50 models |
| GET | `/api/files?repo_id=org/model` | Files in a repo, with sizes and free disk space |
| GET, POST | `/api/folder` | See or change where models are saved: `{"path": "/Volumes/Disk/models", "create": true}` |
| GET | `/api/folders?path=/Volumes` | Folders inside a folder |
| POST | `/api/download` | Download: `{"repo_id": "org/model", "files": ["config.json"]}`. Leave out `files` for the whole repo |
| GET | `/api/list` | Words in the shortlist |
| GET | `/api/favorites` | Favourites |
| PUT, DELETE | `/api/favorites/org/model` | Add or remove a favourite |
| GET, POST, DELETE | `/api/run` | See, start (`{"folder": "org--model"}`) or stop the running model |
| POST | `/api/chat` | Chat: `{"messages": [{"role": "user", "content": "Hi"}]}`. The reply is streamed |

Options for `/api/search`, which can be combined:

| Option | Meaning |
| --- | --- |
| `q=coder` | Name contains this |
| `any=qwen,kimi` | Matches at least one of these words |
| `tags=gguf,text-generation` | Has all of these tags (case-sensitive) |
| `base_model=Qwen/Qwen3-0.6B` | Derived from this model |
| `base_only=1` | Not derived from another model |
| `favorites=1` | Only favourites |
| `sort=downloads` | Or `likes`, `trendingScore`, `createdAt`, `lastModified` |
| `limit=20` | Number of results, up to 100 |

## Security

The app and the model server have no password and accept connections only from this
computer. Do not open them to a network as they are.

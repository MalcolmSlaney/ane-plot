# ANE Plot
A web application for exploring the phonetic relationships between words using Apple's [Acoustic Neighbor Embeddings](https://github.com/apple/ml-acn-embed). It takes in a word and outputs its $n$ nearest phonetic neighbors as an interactive 2D edge-weighted graph

## Key Components:

- **Acoustic Embeddings**: Utilizes Woojay Jeon's (@Apple) [Acoustic Neighbor Embeddings (ACN)](https://github.com/apple/ml-acn-embed) to map words into a high-dimensional space where similar-sounding words are closer together. There is a setting at the top of the page for the dimensionality of the global embedding.
- **t-SNE Projection**: Applies [t-Distributed Stochastic Neighbor Embedding (t-SNE)](https://en.wikipedia.org/wiki/T-distributed_stochastic_neighbor_embedding) to reduce the high-dimensional embeddings into a 2D layout. We get the best results with a large global embedding, choose the neighborhood words, and then reduce to 2D for display.
- **Distance Layout (optional)**: The "Layout" menu switches to a radial view. The query word sits in the centre and each neighbor sits at its true embedding distance from it, so the length of each query link is to scale; dashed rings mark round distances (e.g. 0.2, 0.4, 0.6). Neighbors slide along their ring to avoid overlapping. This view is best with few neighbors: with many, the distances bunch into a narrow band and the clusters that t-SNE shows are lost.
- **Interactive Graph**: Renders query words and their nearest acoustic neighbors using D3.js. Hover over nodes to inspect individual similarity distances.
- **Pronunciation**: Hovering over a word reads it aloud with the browser's built-in text-to-speech. Pick the voice from the "Voice" menu; the page picks a good English voice by default and remembers your choice. Browsers only play sound after you click on the page, so until then the speaker button asks for a click. After that it mutes and unmutes pronunciation.

![Example](ANE_Example_Hello.png)

There is a version running at [https://quickin.stanford.edu/ane](https://quicksin.stanford.edu/ane)
## Setup

### 1. Clone the repository
Because this project depends on `ml-acn-embed` as a Git submodule, you need to make sure the submodule is initialized when you clone the project:

```bash
git clone --recursive git@github.com:kentslaney/acn-plot.git
cd acn-plot
```

*If you already cloned the repository without the `--recursive` flag, you can fetch the submodule by running:*
```bash
git submodule update --init --recursive
```

### 2. Set up the virtual environment
Create a virtual environment and install the required dependencies (including the `ml-acn-embed` package in editable mode):

```bash
python3 -m venv venv
source venv/bin/activate
pip install flask scikit-learn numpy torch torchaudio
pip install -e ml-acn-embed
```

### 3. Download the models and data
Download the pretrained acoustic embedding models and the pruned wakeword dictionary:

```bash
curl -s https://ml-site.cdn-apple.com/models/ml-acn-embed/model.tgz | tar xz
curl -s https://ml-site.cdn-apple.com/models/ml-acn-embed/wakeword.tgz | tar xz
curl -s https://raw.githubusercontent.com/Alexir/CMUdict/master/cmudict-0.7b -o cmudict-0.7b
```

### 4. Run the webserver
Start the Flask application (it runs on port 5001 to avoid conflicts with macOS AirPlay Receiver):

```bash
python app.py
```

By default, neighbors are selected from the specialized wakeword vocabulary. To return only neighbors whose words appear in CMUdict, start the server with:

```bash
python app.py --cmudict_only_neighbors
```

The server uses HTTPS by default, which needs the `cryptography` package. For local use, run it over plain HTTP instead:

```bash
python app.py --nossl --host=127.0.0.1
```

Open your browser and navigate to [http://127.0.0.1:5001](http://127.0.0.1:5001) to interact with the graph!

### 5. Run as a service
To run this as a service (so it starts automatically on reboot) put this into /etc/systemd/system/acn-plot.service
```
[Unit]
Description=Acoustic Neighbor Graph Flask Server
After=network.target nginx.service

[Service]
Type=simple
User=mslaney
WorkingDirectory=/home/mslaney/Projects/acn-plot
# Runs under Conda environment virtualenv python with SIGHUP ignored, reverse proxied plain HTTP on port 5001
# ExecStart=/home/mslaney/miniconda3/envs/ane/bin/python app.py --nossl --host=127.0.0.1 --port=5001 --query_log_
ExecStart=/home/mslaney/miniconda3/envs/ane/bin/gunicorn --workers 1 --bind 0.0.0.0:5001 --timeout 120 wsgi:app
file=/home/mslaney/Projects/acn-plot/acn_queries.log
Restart=always
RestartSec=5
StandardOutput=syslog
StandardError=syslog
SyslogIdentifier=acn-plot

[Install]
WantedBy=multi-user.target
```
To restart the server run
```bash
sudo systemctl restart acn-plot.service
```

## Web API

The server exposes JSON `GET` endpoints with CORS enabled by default (configured via `--cors_origins`, defaulting to `*`; pass a comma-separated list of origins to restrict access, or `none` to disable):

- **`GET /api/embedding`** — Return the embedding for either a word or a sequence of CMUdict/ARPAbet phonemes:
  ```bash
  curl -G "http://127.0.0.1:5001/api/embedding" --data-urlencode "word=hello" --data-urlencode "dim=64"
  curl -G "http://127.0.0.1:5001/api/embedding" --data-urlencode "phonemes=HH AH0 L OW1" --data-urlencode "dim=64"
  ```
  The response contains `query`, `embed_type`, `dim`, and an `embedding` array of that length. Phone responses also include the normalized `phonemes` array. Provide exactly one of `word` or `phonemes`; phonemes are space-separated and vowels include stress digits.

  Word queries use the configured default embedding type (`grapheme` by default); use `embed_type=phone` to look up a word's pronunciation in CMUdict. Phoneme queries use the phone model. Unknown pronunciations and unsupported characters or phonemes return HTTP 400 rather than substituting a different input.

  `dim` (also accepted as `embedding_dim`) defaults to `--embedding_dim` and must name a dimension already loaded by the server; unavailable sizes return HTTP 400 listing the loaded dimensions. The models have fixed dimensions, not arbitrary output sizes. Configure loaded sizes with `--cached_embeddings` and ensure their model directories exist.

- **`GET /api/neighbors`** — Lightweight nearest-neighbor lookup returning ranked words and L2 distances (skips t-SNE and pairwise graph edges):
  ```bash
  curl "http://127.0.0.1:5001/api/neighbors?word=hello&n=5&embed_type=grapheme&dim=64"
  ```
  ```json
  {
    "query": "HELLO",
    "embed_type": "grapheme",
    "dim": 64,
    "neighbors": [
      { "word": "HALO", "distance": 0.42 }
    ]
  }
  ```
- **`GET /api/search`** — Full graph response (`nodes` with 2D t-SNE coordinates and `edges` with pairwise distances/weights), accepting the same query parameters (`word`, `n`, `embed_type`, `dim`).
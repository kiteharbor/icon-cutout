# cutout

Cuts objects out of pictures painted on a plain white ground: game icons, quiz pictures, items
for a shop or an inventory, anything an image model drew "on a white background". A
background-removal model ([BiRefNet](https://github.com/ZhengPeng7/BiRefNet), through
[rembg](https://github.com/danielgatis/rembg)) decides what is the thing, so the pale painted
ground shadow goes and the thing's own white parts (a ball's panels, a book's pages, a snowman)
stay. The white is then taken back out of the soft edge, so the picture has no pale fringe on a
dark card.

It runs on your own computer, on the CPU. The pictures never leave it: the only download is each
model, once.

![Three pictures painted on white, cut by a colour key and by cutout, on a dark card](docs/compare.png)

The usual quick way, a colour key (every pixel lighter than 235 goes), fails both ways: it leaves
the ground shadow and eats the thing's own whites. The pictures above are in
[`examples/pictures`](examples/pictures).

## Setup

Python 3.11 or newer, in a venv of its own (rembg brings onnxruntime, scipy and scikit-image):

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows the venv's Python is `.venv\Scripts\python`. To have a `cutout` command instead, install
the folder: `pip install .` (or `pipx install .`).

Each model is downloaded on its first use from rembg's releases on GitHub, to `~/.rembg/models/`
(`REMBG_HOME` moves it). `birefnet-general` is about 970 MB.

## Use

```bash
.venv/bin/python cutout.py examples/pictures -o out --sheet out/sheet.png
```

- IN: pictures or folders of pictures (png, webp, jpg). Transparent ones are laid on white first.
- Result: `out/<name>.webp`, trimmed to what is drawn and centred in a 512 px square with a 5%
  margin; WebP quality 80, lowered by 5 while the file is over 110 KB. `--format png`,
  `--size`, `--margin`, `--no-trim`, `--quality` and `--max-kb` change that.
- XMP metadata of the input (an AI-generation note, for example) is kept in WebP output.
- `--sheet` writes every result on a cream and on a dark card. Look at the dark one: that is
  where a leftover shadow or a white rim shows.
- A picture the model finds nothing in is skipped with a message, and the run ends with code 1.

## Models

`--model MODEL` for every picture, `--model NAME=MODEL` for one (NAME is the file name without
its extension; repeat the flag).

| Model | Download | Memory | Time per picture | When |
| --- | --- | --- | --- | --- |
| `birefnet-general` (default) | 970 MB | 8 GB | 16 s | best edges; keeps white parts of the thing (the ball's white panels) |
| `birefnet-general-lite` | 220 MB | 6.7 GB | 10 s | when the full model drops a thin part (the full one once cut a bird's branch away) |
| `isnet-general-use` | 180 MB | 1 GB | 1 s | when the thing stands on something that belongs to it (a board under cheeses); also for a smaller computer |
| `birefnet-massive` | 970 MB | 8 GB | 17 s | another try; kept such a board too, but with a pale shadow under it |
| `u2net`, `u2netp` | 175 MB, 5 MB | 0.7 GB, 0.5 GB | under 1 s | rough edges; `u2netp` is for a quick check that everything is installed |

Memory and time: a 1024 px picture on 4 CPU cores. The model decides what is the thing, so what
an object only stands on (a rock under a lizard, a plate under pastries) may go with the ground.
Check the sheet and pin another model for that picture when it should stay.

rembg knows more models. The ones left out either send the picture to a cloud service
(`withoutbg`, `atlascloud`) or have weights for non-commercial use only (`bria-rmbg`), so the
tool refuses them.

## Lessons

- Do not judge a cut on white: put it on a dark card and zoom on the bottom edge.
- A colour threshold for the ground shadow fails both ways: it leaves flecks of the shadow and
  eats the thing's own whites. The model does not.
- `birefnet-general-lite` and `isnet` ate a ball's white wedges; the full model kept them.
- A part painted in exactly the white of the ground, with no shading at all (a flat white page),
  can go with the ground: no model sees an edge there. Painted art is rarely that flat, and the
  example book's pages are shaded by the spine for that reason.

## Development

```bash
.venv/bin/python -m pip install ruff
.venv/bin/python -m unittest discover -s tests    # no model needed
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

`examples/make_samples.py` draws the example pictures in code, and `examples/compare.py` draws
the picture at the top of this page from a run's results.

## Licences

The tool and its example pictures: [MIT](LICENSE). rembg: MIT. BiRefNet's code and weights: MIT.
IS-Net (DIS): Apache 2.0. U2-Net: Apache 2.0. No weights are in this repository; rembg downloads
them. Their authors publish them under those licences; their training sets have terms of their
own, so check them if that matters for your use. The pictures you cut stay yours.

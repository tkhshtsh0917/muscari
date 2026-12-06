# Assets

The mark of muscari and the social preview of the repository, with the scripts that draw them.

| File | What |
| --- | --- |
| `logo.svg`, `logo.png` | the mark: a flower spike of bells on a hexagonal grid; filled bells are the weights of a sparse vector, hollow ones its zeros |
| `social-preview.svg`, `social-preview.png` | 1280 x 640, for the repository's social preview and the top of the README |
| `../docs/assets/logo.svg`, `../docs/assets/favicon.svg` | the mark in the documentation: white bells on the coloured header, and the coloured mark as the favicon |
| `scripts/mark.py` | the mark as an SVG group, shared by the two scripts |
| `scripts/make_logo.py`, `scripts/make_social_preview.py` | write the SVG files; the PNG files are rendered from them |

To draw them again (the preview's text needs the Inter font installed):

```bash
python assets/scripts/make_logo.py --force assets/logo.svg
python assets/scripts/make_logo.py --white --force docs/assets/logo.svg
python assets/scripts/make_logo.py --force docs/assets/favicon.svg
python assets/scripts/make_social_preview.py --force assets/social-preview.svg
rsvg-convert -w 512 -h 512 assets/logo.svg -o assets/logo.png
rsvg-convert -w 1280 -h 640 assets/social-preview.svg -o assets/social-preview.png
```

The mark is the project's own drawing, under the same license as the code.

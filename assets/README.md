# Open-Codecs brand assets

The Open-Codecs mark is an open **C**, a smaller **c**, and a **solid filled
play triangle** (intentionally filled, not outlined), in the gradient
Electric Blue `#168BFF` → Cyan `#04C5E8` → Deep Blue `#0D47A1`. The primary
lockup pairs it with a Midnight Navy + Electric Blue wordmark
(`logo/logo-lockup.png`) or a white wordmark for dark backgrounds
(`logo/logo-lockup-on-dark.png`); the banners add a film-strip motif.

**Tagline:** Build. Encode. Decode. Openly.

## Palette

| Role | Color | Hex |
|---|---|---|
| Primary | Electric Blue | `#168BFF` |
| Accent | Cyan | `#04C5E8` |
| Secondary | Deep Blue | `#0D47A1` |
| Dark neutral | Midnight Navy | `#0B1020` |
| Light surface | Ice White | `#E8F0FF` |
| White | White | `#FFFFFF` |

CSS custom properties are in `reference/brand-colors.css`. Suggested
typography: Inter or a similar modern sans-serif; bold for headings,
regular for supporting text. The wordmark letterforms in the SVGs are
traced outlines, so no font install is needed to render them.

## Formats

Every asset ships as a **vector `.svg`** (infinitely scalable — use it
wherever you can) plus a **`.png` rendered at its real, full size**
(e.g. banners at true 1200×400 / 1920×640, icons at 2048 px).

For a website `<head>`:

```html
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon-180.png">
```

(copies of all three sit at the top of this `assets/` directory).

## What's here

| Path | Contents |
|---|---|
| `banner.png` / `banner-light.png` / `website-hero.png` | Top-level banner conveniences (also under `banners/` with SVGs); `banner.png` is the README hero |
| `social-preview.png` | 1280×640 GitHub social preview, recomposed from `logo/logo-lockup-on-dark.png` — upload via repo **Settings → General → Social preview** (cannot be set from git) |
| `favicon.ico` / `favicon.svg` / `apple-touch-icon-180.png` | Top-level favicon set (see snippet above) |
| `logo/` | Logo icon, lockups (light/on-dark), and variants (gradient, dark, solid blue, monochrome, white, app-icon) |
| `wordmarks/` | Icon-plus-text and text-only wordmarks (dark-mode/light) |
| `app-icons/` | App icon (1024→16 px renders + SVG), Android chrome and Apple touch icons |
| `favicons/` | Favicon artwork (default/dark/light/soft, PNG + SVG, plus `favicon.ico`) |
| `monochrome/` | One-colour marks (black/white, with and without background squares) |
| `file-types/` | File-type icons (PNG/SVG) |
| `social/` | Social platform icons (Discord, LinkedIn, X, YouTube) |
| `reference/` | Colour palette sheet (+ `brand-colors.css`) and docs icons |

Logos, wordmarks, app icons and social icons have transparent backgrounds;
banners and the palette sheet keep their backgrounds.

## Usage

- Use the gradient symbol on light and dark surfaces; use the matching
  lockup/wordmark variant for the background, and monochrome marks when
  colour is unavailable.
- Keep clear space around the mark at least equal to the play triangle's
  height.
- Do not stretch, rotate, outline, or add effects to the logo.

## License

These brand assets are licensed under the **Creative Commons Attribution
4.0 International License (CC BY 4.0)** —
https://creativecommons.org/licenses/by/4.0/

Attribution: © Open-Codecs contributors. When reusing, keep this notice
with the asset. The code in this repository is licensed separately under
MIT OR Apache-2.0 (see the root `LICENSE-MIT` / `LICENSE-APACHE` files);
the CC BY 4.0 terms apply only to the files in this `assets/` directory.
Trademarks and the Open-Codecs name are not licensed by CC BY 4.0.

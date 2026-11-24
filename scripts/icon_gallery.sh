#!/usr/bin/env bash
# Renders the vector icons of the app (omp/src/app/icons) to an SVG sheet, and on macOS also to a PNG
# (Quick Look), without building the app: the icon modules only depend on their pen.
#
#   scripts/icon_gallery.sh [module ...] [-o out_dir]
#
# module: ui, views, comp_mech, comp_phys (default: all). Prints the paths of the written files.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ICONS="$ROOT/omp/src/app/icons"
OUT="${TMPDIR:-/tmp}/omp-icon-gallery"
MODS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -o) OUT="$2"; shift 2 ;;
    *) MODS+=("$1"); shift ;;
  esac
done
[ ${#MODS[@]} -eq 0 ] && MODS=(ui views comp_mech comp_phys)
mkdir -p "$OUT"
WORK="$(mktemp -d)"
SEL="$(printf '"%s",' "${MODS[@]}")"

cat > "$WORK/main.rs" <<EOF
#![allow(dead_code, unused)]
#[path = "$ICONS/pen.rs"] mod pen;
#[path = "$ICONS/ui.rs"] mod ui;
#[path = "$ICONS/views.rs"] mod views;
#[path = "$ICONS/comp_mech.rs"] mod comp_mech;
#[path = "$ICONS/comp_phys.rs"] mod comp_phys;
use pen::{Icon, Pen, to_svg};

fn draw(name: &str) -> Option<Pen> {
    let mut p = Pen::new();
    (ui::draw(name, &mut p) || views::draw(name, &mut p) || comp_mech::draw(name, &mut p) || comp_phys::draw(name, &mut p)).then_some(p)
}

fn main() {
    let sel = [$SEL];
    let sets: Vec<(&str, &[Icon])> = vec![("ui", ui::ALL), ("views", views::ALL), ("comp_mech", comp_mech::ALL), ("comp_phys", comp_phys::ALL)];
    let (cols, cw, ch) = (7usize, 100.0f32, 96.0f32);
    let mut body = String::new();
    let mut y = 10.0f32;
    for (name, set) in sets.iter().filter(|(n, _)| sel.contains(n)) {
        body += &format!(r##"<text x="10" y="{}" font-family="Helvetica" font-size="15" font-weight="bold" fill="#888">{} ({} icons)</text>"##, y + 16.0, name, set.len());
        y += 28.0;
        for (i, icon) in set.iter().enumerate() {
            let (cx, cy) = (10.0 + (i % cols) as f32 * cw, y + (i / cols) as f32 * ch);
            body += &format!(r##"<rect x="{cx}" y="{cy}" width="{}" height="{}" rx="6" fill="#1e1e1e"/>"##, cw - 6.0, ch - 6.0);
            body += &format!(r##"<rect x="{}" y="{}" width="28" height="28" rx="4" fill="#f4f4f4"/>"##, cx + 62.0, cy + 6.0);
            match draw(icon.0) {
                Some(p) => {
                    body += &to_svg(&p.ops, cx + 6.0, cy + 6.0, 48.0, "#e8e8e8");
                    body += &to_svg(&p.ops, cx + 66.0, cy + 40.0, 16.0, "#e8e8e8");
                    body += &to_svg(&p.ops, cx + 66.0, cy + 12.0, 16.0, "#2a2a2a");
                }
                None => body += &format!(r##"<text x="{}" y="{}" font-family="Helvetica" font-size="11" fill="#f55">NOT DRAWN</text>"##, cx + 6.0, cy + 34.0),
            }
            body += &format!(r##"<text x="{}" y="{}" font-family="Helvetica" font-size="10" fill="#bbb">{}</text>"##, cx + 5.0, cy + ch - 12.0, icon.0);
        }
        y += ((set.len() + cols - 1) / cols) as f32 * ch + 10.0;
    }
    // square canvas: Quick Look renders thumbnails on a square and crops anything outside it
    let s = (20.0 + cols as f32 * cw).max(y);
    println!(r##"<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 {s} {s}"><rect width="{s}" height="{s}" fill="#2b2b2b"/>{body}</svg>"##);
}
EOF

rustc --edition 2024 -O -o "$WORK/gallery" "$WORK/main.rs" 2>"$WORK/err.txt" || { cat "$WORK/err.txt"; exit 1; }
NAME="icons-$(IFS=-; echo "${MODS[*]}")"
"$WORK/gallery" > "$OUT/$NAME.svg"
echo "$OUT/$NAME.svg"
if command -v qlmanage >/dev/null 2>&1; then
  qlmanage -t -s 1600 -o "$OUT" "$OUT/$NAME.svg" >/dev/null 2>&1 && echo "$OUT/$NAME.svg.png"
fi

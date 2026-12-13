#!/usr/bin/env bash
# Render slides.qmd and export the reveal.js deck to slides.pdf with DeckTape.
# Requires Quarto and Node.js (npx). Uses a local Chrome/Chromium if found
# (override with CHROME_PATH); otherwise Puppeteer downloads its own browser.
set -euo pipefail
cd "$(dirname "$0")"

CHROME_PATH="${CHROME_PATH:-$(command -v google-chrome || command -v chromium || command -v chromium-browser || true)}"
chrome_args=()
if [[ -n "$CHROME_PATH" ]]; then
  export PUPPETEER_SKIP_DOWNLOAD=true
  chrome_args=(--chrome-path "$CHROME_PATH")
fi

quarto render slides.qmd
# 1050x700 is the reveal.js slide size Quarto uses by default.
npx --yes decktape@3.17.0 reveal --size 1050x700 "${chrome_args[@]}" slides.html slides.pdf

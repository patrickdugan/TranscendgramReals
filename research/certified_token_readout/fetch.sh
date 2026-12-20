#!/usr/bin/env bash
# Run with bash run.sh fetch. Never writes to an existing checkout.
set -euo pipefail
q=e429a24efa74d34c11ca965b7aeab34b8f137ee7
s=ff1f21b842a65bb43b43e4826e0babcc027bb8f4
if [[ ! -f "$Q/SHA256SUMS" ]]; then
  if [[ -z "${HYBRID:-}" ]]; then
    HYBRID="$T/source"
    git init -q --bare "$HYBRID"
    git -C "$HYBRID" fetch -q --depth=1 https://github.com/patrickdugan/hybrid-notebook.git "$q"
  fi
  mkdir -p "$Q"
  git -C "$HYBRID" archive "$q:research/quantum_token_prediction/qtp10" | tar xf - -C "$Q"
fi
mkdir -p "$T/story/storylm/model"
while read -r digest file; do
  case "$file" in
    weights.pt|config.json) path=artifacts/final_model/$file ;;
    *.pkl) path=artifacts/$file ;;
    tokenizer.py) path=src/storylm/tokenization/$file ;;
    storylm/*) path=src/$file ;;
    *) path=$file ;;
  esac
  if [[ ! -f "$T/story/$file" ]]; then
    curl --retry 2 -fsSL "https://raw.githubusercontent.com/pavlosvanis/story-lm/$s/$path" -o "$T/story/$file.part"
    echo "$digest  $T/story/$file.part" | sha256sum --quiet -c -
    mv "$T/story/$file.part" "$T/story/$file"
  fi
done < story.sha256
if [[ ! -f "$T/gutenberg.zip" ]]; then
  curl -fsSL --retry 2 https://raw.githubusercontent.com/nltk/nltk_data/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip -o "$T/gutenberg.zip.part"
  mv "$T/gutenberg.zip.part" "$T/gutenberg.zip"
fi

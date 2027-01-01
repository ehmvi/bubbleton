#!/usr/bin/env bash
# Assemble an unsigned bundle from either a native Nix build or a universal binary.
set -eu
binary=${1:?expected a Mach-O executable}
bundle=${2:?expected the output .app path}
version=${3:?expected the package version}
assets=$(dirname "$0")
mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
install -m755 "$binary" "$bundle/Contents/MacOS/Bubbleton"
install -m644 "$assets/Bubbleton.icns" "$bundle/Contents/Resources/"
install -m644 "$assets/../LICENSE" "$bundle/Contents/Resources/LICENSE"
install -m644 "$assets/../assets/fonts/LICENSE.md" "$bundle/Contents/Resources/SourceSans3-LICENSE.md"
install -m644 "$assets/../assets/RNNOISE-LICENSE.txt" "$bundle/Contents/Resources/RNNOISE-LICENSE.txt"
sed "s/@version@/${version%%-*}/g" "$assets/Info.plist" > "$bundle/Contents/Info.plist"

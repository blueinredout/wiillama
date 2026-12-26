#!/bin/sh
# Build a Wii target with devkitPPC (run inside WSL / Linux / macOS).
#   wii/build.sh app    -> wii/wiillama.dol
#   wii/build.sh test   -> wii/test/wiillama-test.dol
here="$(cd "$(dirname "$0")" && pwd)"
. "$here/env.sh"
case "${1:-app}" in
  app)  cd "$here" && make ;;
  test) cd "$here/test" && make ;;
  clean) cd "$here" && make clean; cd "$here/test" && make clean ;;
  *) echo "usage: $0 [app|test|clean]"; exit 1 ;;
esac

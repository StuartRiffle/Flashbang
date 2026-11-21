#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --release --locked
cp target/release/flashbang-desktop flashbang-desktop

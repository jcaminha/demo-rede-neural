#!/bin/sh
# Baixa 70 mil desenhos de cada animal (cerca de 330 MB) e uma amostra dos traços originais.
set -e
mkdir -p dados
U=https://storage.googleapis.com/quickdraw_dataset/full
for a in cat dog rabbit fish bird butterfly; do
  curl -fsS -r 0-54880079 -o dados/$a.npy "$U/numpy_bitmap/$a.npy"
  curl -fsS -r -1500000 -o dados/$a.nd "$U/simplified/$a.ndjson"
done

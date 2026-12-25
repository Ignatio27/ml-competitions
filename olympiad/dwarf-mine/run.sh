#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
archive=dwarf_mine_dataset.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python model1.py "$archive" train --model first.joblib
python model1.py "$archive" test --model first.joblib --scores test.scores --output test.bin
python solve.py "$archive" train --model rail.joblib
python solve.py "$archive" test --model rail.joblib --scores test3.scores --output test3.bin
python combine.py test
python poses.py train
for module in pathmodel physical; do
    python "$module.py" train
    python "$module.py" test
done
python geomvote.py test
python blend.py test
python pack2.py test blend v1.bin 150 230 100
python refine.py train
for module in augment volume foreground sceneshape; do
    python "$module.py" train
    python "$module.py" test
done
python vote2.py test a
python lastvote.py test sf
python lastvote.py test v
python pack_bands.py

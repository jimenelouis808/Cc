#!/bin/bash
# α estático por campo finito en cada modo elegido, por rondas (primero el modo
# local más intenso de cada dopante); se reanuda: cada SCF deja su dipolo.
set -e
cd "$(dirname "$0")"
NP=${NP:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
RUN=${RUN:-"mpiexec -n $NP gpaw python"}
# Ronda 1
(cd amina_a031_h037 && $RUN ../gpaw_alpha.py mode_1259)
(cd grafitico_g024 && $RUN ../gpaw_alpha.py mode_0955)
(cd pentagono_q029_034_030 && $RUN ../gpaw_alpha.py mode_1252)
(cd piridinico_p037_038 && $RUN ../gpaw_alpha.py mode_1219)
python compare.py || true
# Ronda 2
(cd amina_a031_h037 && $RUN ../gpaw_alpha.py mode_1388)
(cd grafitico_g024 && $RUN ../gpaw_alpha.py mode_1252)
(cd pentagono_q029_034_030 && $RUN ../gpaw_alpha.py mode_1378)
(cd piridinico_p037_038 && $RUN ../gpaw_alpha.py mode_1376)
python compare.py || true
# Ronda 3
(cd amina_a031_h037 && $RUN ../gpaw_alpha.py mode_1143)
(cd grafitico_g024 && $RUN ../gpaw_alpha.py mode_0976)
(cd pentagono_q029_034_030 && $RUN ../gpaw_alpha.py mode_1325)
(cd piridinico_p037_038 && $RUN ../gpaw_alpha.py mode_0992)
python compare.py || true

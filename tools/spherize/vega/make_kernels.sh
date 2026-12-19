#!/bin/bash
# The Vega 1 Pro's two VAMP kernels: vega attaches at tcp_right, vegal at
# tcp_left. The recipe is Rainbow's (../rainbow/fingers/make_kernels.sh):
# cricket in Docker, pass 1 (loop templates) numbers frames and spheres,
# ../rainbow/make_cricket_config.py adds per-link sphere clusters (size 8),
# pass 2 renders resources/templates/*_clustered.hh. Finger spheres are kept
# (open); compiling the attachment hand's fingers out is not done yet.
#
#   tools/spherize/vega/make_kernels.sh SPHERIZED.urdf SRDF OUTDIR  -> OUTDIR/{vega,vegal}.hh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
URDF=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); SRDF=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
OUT=$(mkdir -p "$3" && cd "$3" && pwd)
PY=${PY:-/Users/tlp/Documents/GitHub/NQR/.pixi/envs/nhpn-ik/bin/python}
HERE=$ROOT/tools/spherize/vega
RUN=$OUT/run
mkdir -p $RUN/vega $RUN/templates
cp $ROOT/resources/templates/*.hh $RUN/templates/
cp $URDF $RUN/vega/vega_spherized.urdf; cp $SRDF $RUN/vega/vega.srdf
DOCKER=(docker run --rm --cpus=4 --memory=6g -v "$RUN:/mount" --user "$(id -u):$(id -g)" cricket:latest)
kernel() {  # OUT NAME EE
  local o=$1 name=$2 ee=$3 urdf=vega/vega_spherized.urdf srdf=vega/vega.srdf
  cat > $RUN/${o}_p1.json <<J
{"name": "$name", "urdf": "$urdf", "srdf": "$srdf", "end_effector": "$ee", "resolution": 32,
 "template": "templates/fk_template_loop.hh", "subtemplates": [{"name": "ccfk", "template": "templates/ccfk_template_loop.hh"}],
 "output": "${o}_p1.hh"}
J
  "${DOCKER[@]}" /mount/${o}_p1.json -t /mount/${o}_p1.hh -o /mount/${o}_p1_out.json > $RUN/${o}_p1.log 2>&1
  (cd $RUN && PYTHONPATH=$HERE:$HERE/../rainbow $PY $HERE/../rainbow/make_cricket_config.py ${o}_p1_out.json $urdf $name $ee ${o}_h.json 8 $urdf $srdf)
  $PY - <<P
import json
p = "$RUN/${o}_h.json"
d = json.load(open(p))
d["template"] = "templates/fk_template_clustered.hh"
d["subtemplates"] = [{"name": "ccfk", "template": "templates/ccfk_template_clustered.hh"}]
json.dump(d, open(p, "w"), indent=1)
P
  "${DOCKER[@]}" /mount/${o}_h.json -t /mount/${o}.hh -o /mount/${o}_out.json > $RUN/${o}_h.log 2>&1
  cp $RUN/${o}.hh $OUT/${o}.hh
  echo "$o: $(grep -m1 'n_spheres' $OUT/${o}.hh | tr -s ' ') $(grep -m1 'dimension' $OUT/${o}.hh | tr -s ' ')"
}
kernel vega Vega tcp_right
kernel vegal Vegal tcp_left

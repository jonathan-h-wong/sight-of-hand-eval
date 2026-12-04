# HOISDF (amathislab/HOISDF, released DexYCB weights, setting 'dexycb') on the common split plus a random reproduction
# sample of its own test list. Light GPU pod (sight-of-hand scripts/runpod/light_gpu_bootstrap.sh), launched with
# sight-of-hand's b0_submit.sh; this repo's code comes from $EVAL_CODE (tarball on S3).
# Env: EVAL_CODE, SPLIT (S3 prefix of the frozen split, frames.parquet), REPRO (extra random frames, 2000).
set -ex
W=/workspace; B=s3://xray-hands
mkdir -p $W/eval && aws s3 cp --quiet $EVAL_CODE - | tar -xzf - -C $W/eval
python3 -c 'import torch' 2>/dev/null || pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
apt-get install -y -qq unzip > /dev/null 2>&1 || true
pip install -q configargparse tqdm matplotlib opencv-python-headless scipy kornia trimesh chumpy tensorboard pillow pandas pyarrow \
  open3d || pip install -q configargparse tqdm matplotlib opencv-python-headless scipy kornia trimesh chumpy tensorboard pillow pandas pyarrow
python3 -c 'import open3d' 2>/dev/null || { mkdir -p /tmp/o3d/open3d && echo "" > /tmp/o3d/open3d/__init__.py; export PYTHONPATH=$PYTHONPATH:/tmp/o3d; }
git clone -q https://github.com/amathislab/HOISDF $W/hoisdf && git -C $W/hoisdf checkout -q 666e5b7
H=$W/hd; mkdir -p $H/ann $H/fast $H/img $H/dex
# weights, templates, annotations, test SDFs (all of test.zip: the dataset indexes the full sorted SDF list)
for f in ckpts simple_ycb_models; do aws s3 cp --quiet $B/raw/hoisdf/$f.zip $H/$f.zip && (cd $H && python3 -m zipfile -e $f.zip .); done
aws s3 cp --quiet $B/raw/hoisdf/annotations.zip $H/annotations.zip
# raw/hoisdf/test.zip in the bucket is truncated (15.3 of 19.3 GB): take the Zenodo original (md5-checked) once and keep
# a verified copy next to it
MD5=23b7454f2bc940229f85b7042045f4fd
if aws s3 ls $B/raw/hoisdf/test_verified.zip > /dev/null; then aws s3 cp --quiet $B/raw/hoisdf/test_verified.zip $H/test.zip
else
  U="https://zenodo.org/api/records/11668766/files/test.zip/content"; SZ=19285092941
  for i in $(seq 30); do  # resumable: long transfers from Zenodo drop
    curl -sL --connect-timeout 30 -C - -o $H/test.zip "$U" || true
    [ "$(stat -c %s $H/test.zip 2>/dev/null || echo 0)" = $SZ ] && break; echo "retry $i at $(stat -c %s $H/test.zip)"; sleep 10
  done
  [ "$(md5sum $H/test.zip | cut -c1-32)" = $MD5 ] || { echo "test.zip md5 mismatch"; exit 1; }
  aws s3 cp --quiet $H/test.zip $B/raw/hoisdf/test_verified.zip
fi
(cd $H/fast && (unzip -q ../test.zip || python3 -m zipfile -e ../test.zip .)) && rm $H/test.zip
find $H -maxdepth 3 -type d | head -30; ls $H/fast/*; find $H -name "*.pth*"
# frames: the split + a seeded random sample of HOISDF's own list
aws s3 cp --quiet $SPLIT/frames.parquet $W/frames.parquet
python3 - <<EOF
import json, zipfile, random, pandas as pd
z = zipfile.ZipFile("$H/annotations.zip"); d = json.loads(z.read("annotation_folder/dex_ycb_s0_test_data_cut.json"))
lcd = list(pd.read_parquet("$W/frames.parquet").hoisdf_id)
rest = sorted(set(d) - set(lcd), key=lambda k: int(k[3:])); random.Random(0).shuffle(rest)
ids = lcd + rest[:int("${REPRO:-2000}")]
json.dump({k: d[k] for k in ids}, open("$H/ann/dex_ycb_s0_test_data_cut.json", "w"))
open("$W/members.txt", "w").write("\n".join(sorted({p for k in ids for p in (d[k]["color_file"], d[k]["label_file"])})) + "\n")
print(len(ids), "frames")
EOF
SUBJ=$(cut -d/ -f1 $W/members.txt | sort -u)
for s in $SUBJ; do echo $s; done | xargs -P 10 -I{} sh -c "aws s3 cp --quiet $B/raw/dexycb/{}.tar.gz - | tar -xzf - -C $H/dex -T $W/members.txt 2>/dev/null; echo got {}" || true
aws s3 cp --quiet $B/raw/dexycb/models.tar.gz - | tar -xzf - -C $H/dex
ls $H/dex; find $H/dex -name "color_*.jpg" | wc -l
mkdir -p $W/hoisdf/tool/mano_models && aws s3 cp --quiet $B/raw/mano/mano_v1_2.zip $W/mano.zip && \
  (cd $W && python3 -m zipfile -e mano.zip m && cp m/mano_v1_2/models/MANO_*.pkl $W/hoisdf/tool/mano_models/)
SIMPLE=$(dirname $(find $H -name textured_simple_2000.obj | head -1)); SIMPLE=$(dirname $SIMPLE)
FAST=$(dirname $(dirname $(find $H/fast -name sdf_index.npy | head -1))); echo FAST $FAST; ls $FAST
CK=$(find $H -path "*dexycb/*" -name "*.pth.tar" | grep -v full | head -1)
cd $W/hoisdf
python3 - <<EOF
import re
p = "main/config.py"; s = open(p).read()
rep = {"setting": '"dexycb"', "object_models_dir": '"$H/dex/models"', "annotation_dir": '"$H/ann"',
       "simple_object_models_dir": '"$SIMPLE"', "dexycb_data_dir": '"$H/dex"', "fast_data_dir": '"$FAST"',
       "image_fast_path": '"$H/dex"', "output_dir": '"$W/hout"', "num_thread": "8"}
for k, v in rep.items():
    s, n = re.subn(rf"^(\s*){k} = .*$", rf"\g<1>{k} = {v}", s, flags=re.M); assert n >= 1, k
open(p, "w").write(s)
EOF
grep -n "setting =\|_dir =\|fast_path =" main/config.py
python3 $W/eval/scripts/bench/hoisdf/dump.py --ckpt $CK --out $OUT/hoisdf

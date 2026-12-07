# HORT (zerchen/hort) + its WiLoR hand, then MCC-HO (janehwu/mcc-ho) on that hand, on the DexYCB common split. GPU pod with the CUDA devel image (light bootstrap
# of sight-of-hand, launched with its b0_submit.sh); pytorch3d and HORT's pointnet2_ops are built here if no wheel fits.
# Env: EVAL_CODE (this repo, S3 tarball), GT (S3 gt.npz of the split), LIMIT (smoke test),
#   HORT_FROM (S3 dir of a finished HORT dump: skip HORT, run MCC-HO on those hands), MCCHO_ROWS.
set -ex
W=/workspace; B=s3://xray-hands
mkdir -p $W/eval && aws s3 cp --quiet $EVAL_CODE - | tar -xzf - -C $W/eval
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglu1-mesa libglib2.0-0 > /dev/null || true
export PYOPENGL_PLATFORM=egl
pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
git clone -q https://github.com/zerchen/hort $W/hort && git -C $W/hort checkout -q 77ae4f4
cd $W/hort
grep -v -E "^(gradio|chumpy|hydra|ipython|gym)" requirements.txt > /tmp/req.txt
pip install -q -r /tmp/req.txt "git+https://github.com/zerchen/chumpy" pandas pyarrow boto3 "pyglet<2" typeguard==2.13.3
PV=$(python3 -c "import sys; print(f'py3{sys.version_info.minor}')")
pip install -q --no-index pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/${PV}_cu121_pyt241/download.html || \
  (export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"; pip install -q --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8")
python3 -c "import pytorch3d; print('pytorch3d', pytorch3d.__version__)"
aws s3 cp --quiet $GT $W/gt.npz
if [ -n "${HORT_FROM:-}" ]; then
  aws s3 sync --quiet $HORT_FROM $OUT/hort
else
(export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"; cd hort/models/tgs/models/snowflake/pointnet2_ops_lib && pip install -q --no-build-isolation .)
mkdir -p pretrained_models mano_data/mano
aws s3 cp --quiet $B/raw/baselines/wilor/wilor_final.ckpt pretrained_models/
aws s3 cp --quiet $B/raw/baselines/wilor/detector.pt pretrained_models/
aws s3 cp --quiet $B/raw/baselines/hort/hort_final.pth.tar pretrained_models/
aws s3 cp --quiet $B/raw/mano/mano_v1_2.zip /tmp/mano.zip && (cd /tmp && python3 -m zipfile -e mano.zip m) && \
  cp /tmp/m/mano_v1_2/models/MANO_RIGHT.pkl mano_data/mano/
python3 $W/eval/scripts/bench/hort/dump.py --gt $W/gt.npz --out $OUT/hort ${LIMIT:+--limit $LIMIT}
fi
cat $OUT/hort/_summary.json | head -c 600
# MCC-HO on the WiLoR hand (main row) and on the GT hand (its paper's setting, upper bound)
git clone -q https://github.com/janehwu/mcc-ho $W/mccho && git -C $W/mccho checkout -q 1462746
# torch 2 removed torch._six; numpy >= 1.24 removed np.float (both checked: the model then builds and its checkpoint
# loads with no missing or unexpected keys)
sed -i 's/^from torch._six import inf$/from torch import inf/' $W/mccho/util/misc.py
sed -i 's/dtype=np\.float)/dtype=np.float64)/' $W/mccho/util/pos_embed.py
pip install -q omegaconf plotly
aws s3 cp --quiet $B/raw/baselines/mcc_ho/mccho_best_checkpoint.pth $W/mccho/
cd $W/mccho
# MCCHO_ROWS: which rows this job runs (~18 s/frame each on an RTX 6000 Ada: one row per job fits the deadline)
for r in ${MCCHO_ROWS:-mccho mccho_gthand}; do
  if [ $r = mccho ]; then H="--hands $OUT/hort"; else H="--gt-hand"; fi
  python3 $W/eval/scripts/bench/mccho/dump.py --gt $W/gt.npz $H --checkpoint mccho_best_checkpoint.pth \
    --out $OUT/$r ${LIMIT:+--limit $LIMIT}
  head -c 400 $OUT/$r/_summary.json
done

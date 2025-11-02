# HaMeR: Hand Mesh Recovery
Code repository for the paper:
**Reconstructing Hands in 3D with Transformers**

> original README: [README.md](README.md)

## Setup env

```shell
git submodule update --init --recursive

uv sync
source .venv/bin/activate
uv pip install pip
uv pip install git+https://github.com/facebookresearch/detectron2 --no-build-isolation
uv pip install git+https://github.com/mattloper/chumpy --no-build-isolation
uv pip install third-party/ViTPose
uv pip install git+https://github.com/facebookresearch/pytorch3d.git --no-build-isolation
```

## Download resources

```shell
bash fetch_demo_data.sh
wget https://github.com/JonathanLehner/Colab-collection/releases/download/MANO/mano_v1_2.zip
unzip mano_v1_2.zip
mv mano_v1_2/models/MANO_*.pkl _DATA/data/mano/
rm -r mano_v1_2
```

## Run demo

```shell
python demo_lf.py --img_folder example_data --out_folder demo_out --batch_size=48 --side_view --save_mesh
```

For video input:

```shell
python demo_lf_video.py --out_folder demo_out --batch_size=48 --save_mesh --start 0 --end -1 --step 3 --inp_video demo_in/shuffledance.mp4
```
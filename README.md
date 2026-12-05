# AUHead-au2flame

AU-to-FLAME rendering utilities for AUHead. The demo renders landmark and mesh views for selected facial Action Units.

## Contributors

- [Zhenglin Zhou](https://github.com/ZhenglinZhou) — AUHead co-author and author of the original AU-to-FLAME implementation, shared with permission.
- [Jiayi Lyu](https://github.com/laura990501) — AUHead release and integration.

# Installation

### Installing PyTorch3D

```bash
pip install numpy==1.23.5
pip install chumpy

# save demo video
pip install imageio
```

Install using pip (ref: [pytorch3d](https://github.com/facebookresearch/pytorch3d/discussions/1752)):

```
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==<version>+<OPTIONAL_commit_hash>pt<PyTorch_version><compute_platform>
```

Where `<compute_platform>` is, as in PyTorch, one of `cpu`, `cu<CUDA_short_version>` (e.g. `cu121`, `cu118`, `cu102`), or `rocm<ROCM_version>` (not supported right now).

For example, the newest pytorch3d tag (as of writing) `v0.7.8`, PyTorch 2.7.1 with CUDA 12.6:

```
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.8+pt2.7.1cu126
```

### Runtime files

Place the ARKit-to-FLAME transformation matrix `mat_final.npy` in the repository root. [Matrix download](https://huggingface.co/datasets/H-Liu1997/BEAT2_Tools/blob/main/mat_final.npy)

The demo also requires a compatible `FlameHead` adapter at `flame_model/flame.py`, its implementation dependencies, and FLAME 2020 model assets under `flame_model/assets/`. Obtain the adapter and assets separately under their applicable licenses. [FLAME downloads and license](https://flame.is.tue.mpg.de/)

## Usage

Generates a video of AU controlling the opening of eyes and mouth.

```bash
cd au2flame
python3 au_to_flame.py
```

The demo enters the debugger before saving `output.gif`. Enter `c` to continue.

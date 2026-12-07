<h1 align="center">PanGaussian</h1>

<p align="center"><strong>Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing</strong></p>

<p align="center">
  Tao Ma<sup>1,2</sup> · Chaohui Yu<sup>3,4</sup> · Shu-Yu Chen<sup>2</sup> · Fan Wang<sup>3</sup> · Yu-Kun Lai<sup>5</sup> · Lin Gao<sup>1,2</sup>
</p>

<p align="center">
  <sup>1</sup> University of Chinese Academy of Sciences ·
  <sup>2</sup> Institute of Computing Technology, Chinese Academy of Sciences<br>
  <sup>3</sup> DAMO Academy, Alibaba Group · <sup>4</sup> Hupan Lab · <sup>5</sup> Cardiff University
</p>

<p align="center">
  <a href="#method">Method</a> · <a href="#quick-start">Quick start</a> ·
  <a href="docs/workflows.md#desktop-editor">Editor guide</a> · <a href="#citation">Citation</a>
</p>

![PanGaussian Studio showing an entity outlined in cyan in a reconstructed office, alongside selection, translation and export controls.](assets/studio.png)

*PanGaussian Studio on Replica Office-0. Selecting an entity identifies a set of 3D Gaussians that can be inspected and edited from other cameras.*

## Method

PanGaussian learns a hierarchy of 3D segments from multi-view 2D masks on a frozen Gaussian scene. The Jittor implementation trains a 16-dimensional semantic feature per Gaussian while retaining the scene's original geometry and appearance during segmentation.

1. **Associate masks across views.** Render Gaussian IDs for the registered cameras, project each 2D mask onto the visible Gaussians and group corresponding masks in a graph. These groups supervise the entity field.
2. **Learn the hierarchy.** Optimize the field through differentiable rendering and cluster its features into entities. At finer levels, align candidate masks with their parent segments and train the features used to split those parents.
3. **Query and edit in 3D.** Pick an entity or supply feature prompts. Translate or remove the selected Gaussians across views, export a scene or object, and fit the visible surroundings of a removal to externally filled RGB views.

## Quick start

### 1. Install

Use Linux with an NVIDIA GPU, a C++17 host compiler and GLM headers (Ubuntu package `libglm-dev`). The tested environment uses Python 3.12, Jittor 1.3.11.0 and CUDA Toolkit 12.4 with the nvcc compiler and the cuBLAS, cuRAND and NPP development headers. The desktop editor also requires an OpenGL-capable X11 display.

```bash
git clone https://github.com/IGLICT/PanGaussian_Jittor.git
cd PanGaussian_Jittor
python -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export conv_opt=1 use_mkl=0
export nvcc_path=$(command -v nvcc)
python -m pip install -r requirements.txt
bash rasterizer/build.sh
python -c 'import jittor as jt; jt.flags.use_cuda=1; print(jt.ones((1,)).numpy())'
```

Jittor compiles operators on first use. By default the rasterizer build targets the first GPU listed by `nvidia-smi`. Set `CUDAARCHS` to the compute capability of your target GPU when it differs. For a custom GLM installation, set `GLM_INCLUDE_DIR` to the directory containing `glm/`.

### 2. Prepare a scene

Start from an existing 3D Gaussian Splatting reconstruction. Use undistorted images and a matching COLMAP `PINHOLE` or `SIMPLE_PINHOLE` camera model. Prepare 2D instance masks externally with CropFormer, SAM3 or another predictor.

```text
scenes/my_scene/
├── point_cloud.ply           # trained 3DGS with scale, rotation, opacity and SH color
├── images/
│   ├── frame_001.png
│   └── frame_002.png
├── sparse/0/                 # registered COLMAP cameras and images, binary or text
└── sam/
    ├── frame_001_e.npz       # entity masks for this camera
    ├── frame_001_sam3.npz    # optional finer masks
    └── …                     # matching stacks for the other training views
```

Each NPZ contains an `arr_0` boolean array of shape `(number_of_masks, height, width)` in image coordinates. Use the camera image's relative path, without its extension, as the mask basename. Preserve subdirectories for nested image names. The wrapper also detects legacy `*_nms.npz` finer masks.

### 3. Train and open the editor

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --levels 3
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

Select **Entity** under **Method** and right-click an object. Switch cameras to inspect the selection. Enable **Drag selected object** to move it, or use **Remove selected object**, then **Save edited scene** to write a new PLY. For entity-only input, use `--levels 1`. The hierarchy can stop early when the finer masks provide no further split.

## Workflows

| Task | Entry point |
| --- | --- |
| Train with cached projections or memory-mapped scratch files | [Training and storage](docs/workflows.md#training-and-storage) |
| Select, translate, remove, undo and export in the desktop editor | [Desktop editor](docs/workflows.md#desktop-editor) |
| Transfer foreground and background prompts to other cameras | [Cross-view queries](docs/workflows.md#transfer-a-prompt-across-views) |
| Extract an object and render previews without opening a window | [Headless selection](docs/workflows.md#headless-selection) |
| Refine a removed region using externally filled RGB images | [Local 3D repair](docs/workflows.md#fit-an-object-repair) |

## Citation

To cite the Jittor implementation, use the following software citation or the repository's [citation metadata](CITATION.cff).

```bibtex
@misc{ma2026pangaussianjittor,
  author = {Ma, Tao and Yu, Chaohui and Chen, Shu-Yu and Wang, Fan and Lai, Yu-Kun and Gao, Lin},
  title = {{PanGaussian} for {Jittor}},
  year = {2026},
  howpublished = {GitHub repository},
  url = {https://github.com/IGLICT/PanGaussian_Jittor}
}
```

## Acknowledgments and license

The renderer builds on the Gaussian Splatting rasterizer from Inria and MPII. The Jittor binding follows the allocation strategy in JGaussian. The editor adapts the OmniSeg3D-GS viewer, and the scene loader uses the COLMAP model reader. [JGaussian](https://github.com/IGLICT/JGaussian) · [Third-party notices](THIRD_PARTY_NOTICES.md)

PanGaussian contributions are available for non-commercial research. Upstream components retain their respective terms. [License](LICENSE.md)

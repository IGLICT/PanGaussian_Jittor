<h1 align="center"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/icon.png" alt="" width="44" align="absmiddle"> PanGaussian</h1>

<p align="center"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/research-partners.png" width="500" alt="Institute of Computing Technology, Chinese Academy of Sciences · Alibaba DAMO Academy · Alibaba Group"></p>

<p align="center"><strong>Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing</strong></p>

<p align="center">Tao Ma · Chaohui Yu · Shu-Yu Chen · Fan Wang · Yu-Kun Lai · Lin Gao<br>
<strong>AAAI 2027</strong> &nbsp; / &nbsp; Native Jittor implementation</p>

<p align="center">
  <a href="https://marine318.github.io/PanGaussian/"><strong>Project page ↗</strong></a> &nbsp; / &nbsp;
  <a href="https://marine318.github.io/PanGaussian/assets/paper.pdf">Paper PDF</a> &nbsp; / &nbsp;
  <a href="https://github.com/Marine318/PanGaussian">PyTorch</a> &nbsp; / &nbsp;
  <a href="https://github.com/IGLICT/PanGaussian_Jittor">Jittor</a>
</p>

<table align="center">
    <thead><tr><th scope="col" width="50%">Gaussian point cloud</th><th scope="col" width="50%">3DGS rendering</th></tr></thead>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">Original color</th></tr>
      <tr>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-rgb.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-rgb.webp" width="100%" alt="Gaussian point cloud, original color, armchairs view"></a></td>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-render.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-render.webp" width="100%" alt="3DGS rendering, original color, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L0 · Coarse segmentation</th></tr>
      <tr>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-l0.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-l0.webp" width="100%" alt="Gaussian point cloud, l0 · coarse segmentation, armchairs view"></a></td>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l0.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l0.webp" width="100%" alt="3DGS rendering, l0 · coarse segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L1 · Middle segmentation</th></tr>
      <tr>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-l1.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud-l1.webp" width="100%" alt="Gaussian point cloud, l1 · middle segmentation, armchairs view"></a></td>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l1.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l1.webp" width="100%" alt="3DGS rendering, l1 · middle segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
    <tbody>
      <tr><th scope="rowgroup" colspan="2">L2 · Fine segmentation</th></tr>
      <tr>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-cloud.webp" width="100%" alt="Gaussian point cloud, l2 · fine segmentation, armchairs view"></a></td>
        <td><a href="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l2.webp"><img src="https://raw.githubusercontent.com/Marine318/PanGaussian/main/docs/assets/room0-30-splat-l2.webp" width="100%" alt="3DGS rendering, l2 · fine segmentation, armchairs view"></a></td>
      </tr>
    </tbody>
</table>

<p align="center"><em><strong>Replica Room-0.</strong> The original PyTorch model, seen from one camera. Each segmentation row uses the same label colors across both columns.</em><br>
<a href="https://marine318.github.io/PanGaussian/#room-comparison">Compare three viewpoints</a> &nbsp;·&nbsp; <a href="https://marine318.github.io/PanGaussian/#point-clouds">Rotate the room in 3D</a> &nbsp;·&nbsp; <a href="https://marine318.github.io/PanGaussian/#explore">Inspect the masks</a></p>

This is the native Jittor implementation of PanGaussian. The segmentation field, differentiable renderer, cross-view queries and editor run in Jittor. Prepare the 2D masks externally and train the hierarchy on a frozen 3DGS reconstruction.

[Installation](#installation) · [Training](#train-on-a-scene) · [Desktop editor](#desktop-editor) · [Workflows](docs/workflows.md) · [Citation](#citation)

## Installation

The tested setup uses Linux, Python 3.12, Jittor 1.3.11.0 and CUDA Toolkit 12.4. Building the rasterizer requires an NVIDIA GPU, a C++17 compiler, GLM headers (`libglm-dev` on Ubuntu), `nvcc`, and the cuBLAS, cuRAND and NPP development headers.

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

When updating an existing checkout, rerun `bash rasterizer/build.sh` before opening a scene. Jittor compiles operators on first use. The build targets the first GPU listed by `nvidia-smi`. Set `CUDAARCHS` for another architecture or `GLM_INCLUDE_DIR` for a custom GLM installation.

## Train on a scene

Prepare instance masks with CropFormer, SAM3 or another 2D predictor.

```text
scenes/my_scene/
├── point_cloud.ply             # trained 3DGS
├── images/frame_001.png        # undistorted camera images
├── sparse/0/                   # registered COLMAP cameras and poses
└── sam/
    ├── frame_001_e.npz         # entity masks
    └── frame_001_sam3.npz      # finer masks, when available
```

Use a COLMAP `PINHOLE` or `SIMPLE_PINHOLE` model in text or binary format. Each mask file holds an `arr_0` boolean array of shape `(count, height, width)`. Keep the image basenames and any subdirectories. Legacy `*_nms.npz` files are also accepted for the finer masks.

```bash
bash scripts/run_pangaussian.sh scenes/my_scene runs/my_scene --levels 3
```

Use `--levels 1` for whole entities. To fit new Jittor fields over an existing parent hierarchy, pass `--parent-model runs/original_hierarchy`. At finer levels, candidate masks split their parent entities. Training stops when the candidates yield no additional split. [Training options and memory-mapped storage](docs/workflows.md#training-and-storage)

## Desktop editor

```bash
python semantic_gui.py --scene scenes/my_scene --output runs/my_scene --exports-dir edits
```

![The native Jittor editor shows the Replica Room-0 living room. The coffee table is highlighted in turquoise, and the scene inspector shows its selection and editing controls.](assets/studio.png)

*Replica Room-0, camera 130. The coffee table is selected at the entity level. The selection contains 15,443 points in the Gaussian point cloud.*

The editor needs an OpenGL-capable X11 display. Choose **Entity**, right-click an object and switch cameras to inspect it. Use **Drag selected object** or **Remove selected object**, then **Save edited scene** to write a new PLY. [Editor controls](docs/workflows.md#desktop-editor)

<details>
<summary>Queries, headless selection and local repair</summary>

- [Transfer a foreground/background prompt across cameras](docs/workflows.md#transfer-a-prompt-across-views)
- [Extract an object and render it from registered views](docs/workflows.md#headless-selection)
- [Fit the neighborhood of a removed object to background-filled views](docs/workflows.md#fit-an-object-repair)

</details>

## Citation

```bibtex
@inproceedings{ma2027pangaussian,
  title     = {Beyond Rendering: Panoptic Multi-Granularity Segmentation for Interactive 3D Scene Editing},
  author    = {Ma, Tao and Yu, Chaohui and Chen, Shu-Yu and Wang, Fan and Lai, Yu-Kun and Gao, Lin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

<details>
<summary>Cite this Jittor implementation</summary>

The implementation also has [software citation metadata](CITATION.cff).

```bibtex
@misc{ma2026pangaussianjittor,
  author = {Ma, Tao and Yu, Chaohui and Chen, Shu-Yu and Wang, Fan and Lai, Yu-Kun and Gao, Lin},
  title = {{PanGaussian} for {Jittor}},
  year = {2026},
  howpublished = {GitHub repository},
  url = {https://github.com/IGLICT/PanGaussian_Jittor}
}
```

</details>

<details>
<summary>Author affiliations</summary>

Tao Ma (1, 2), Chaohui Yu (3, 4), Shu-Yu Chen (2), Fan Wang (3), Yu-Kun Lai (5), Lin Gao (1, 2).

1. University of Chinese Academy of Sciences
2. Institute of Computing Technology, Chinese Academy of Sciences
3. DAMO Academy, Alibaba Group
4. Hupan Lab
5. School of Computer Science & Informatics, Cardiff University

</details>

## Acknowledgments and license

The renderer builds on the Inria and MPII Gaussian Splatting rasterizer. The binding follows [JGaussian](https://github.com/IGLICT/JGaussian). The desktop editor adapts the OmniSeg3D-GS viewer, and the scene loader uses the COLMAP model reader.

PanGaussian is licensed for non-commercial research. Third-party components retain their upstream licenses. [License](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

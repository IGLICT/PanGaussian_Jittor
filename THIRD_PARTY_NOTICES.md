# Third-party notices

- The differentiable rasterizer and the GraphDeco camera helpers include code from Inria and MPII. The full Gaussian-Splatting License applies to those files and their derivatives. [License](rasterizer/LICENSE.md)
- The rasterizer builds against the system GLM headers. [GLM license](https://github.com/g-truc/glm/blob/master/copying.txt)
- The desktop editor adapts the OmniSeg3D-GS viewer, including work derived from Gaussian Splatting and Gaussian Grouping. The PanGaussian changes connect frozen fields, hierarchy selection and persistent PLY edits. The original attribution is retained in the source. [OmniSeg3D-GS license](licenses/OmniSeg3D-GS.txt) · [Gaussian Grouping license](licenses/Gaussian-Grouping.txt)
- The COLMAP model reader retains the BSD notice of ETH Zurich and UNC Chapel Hill. [Source and license](utils/read_write_model.py)
- The Jittor operator binding follows the two-stage allocation approach of IGLICT's JGaussian. PanGaussian's own feature channels, maximum-weight IDs, frozen-ray sampler and Gaussian-Splatting CUDA kernels are retained. [JGaussian](https://github.com/IGLICT/JGaussian)

CUDA Path Tracer
================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 3**

* Sirui Zhu
  * [LinkedIn](https://www.linkedin.com/in/sirui-zhu-28a24a260/)
* Tested on: Windows 11, i7-13620H, RTX 4060 (Personal)

## Showcase

![Bastion](Bastion.png) 
![Gems](gems.png) 


### Gem Material Settings
- **Blue Diamond:** Total internal reflection  
- **Purple Gem:** Reflection with roughness = 0.2  
- **Pink Heart:** Reflection with roughness = 0.8  
- **Yellow Glass:** Refractive with IOR = 0.5  
- **Cube Desk:** Perfect specular  

---

## Render Features

### Diffuse Shading
| ![Diffuse](Diffuse.png) |
|:--:|
| *Lambertian diffuse reflection using cosine-weighted hemisphere sampling.* |

---

### Anti-Aliasing
| Without AA | With AA |
|:--:|:--:|
| ![Before](BeforeA.png) | ![After](AfterA.png) |
| *Before Anti-Aliasing* | *Stochastic jitter-based supersampling* |

For anti-aliasing I jitter the primary ray across the pixel footprint each iteration by sampling a Gaussian offset, storing the weight alongside the path so the final accumulation properly normalizes the stratified samples. 

---

### Reflection
| Perfect Specular | Glossy Reflection |
|:--:|:--:|
| ![Specular](Specular.png) | ![Glossy](Glossy.png) |
| *Ideal mirror reflection* | *Reflection with roughness* |

Perfect mirrors use a precise reflection vector, while glossy materials add a random offset based on roughness to create softer reflections.  

Reference: https://raytracing.github.io/books/RayTracingInOneWeekend.html#metal/fuzzyreflection

---

### Refraction
| IOR = 1.5 | IOR = 2.417 (Total Internal Reflection) |
|:--:|:--:|
| ![IOR = 1.5](Refractive.png) | ![IOR = 2.417 Total Internal Reflection](TIR.png) |
| *Dielectric* | *Total Internal Reflection at high IOR* |

Transparent materials evaluate Snell’s law with the per-material index of refraction, pick the appropriate eta ratio depending on whether the ray is entering or exiting, and automatically switch to Schlick-weighted reflection when the Fresnel term dominates or total internal reflection occurs.

Reference: https://raytracing.github.io/books/RayTracingInOneWeekend.html#metal/fuzzyreflection

---

### Depth of Field
| No DOF | Focal Distance = 5.0 |
|:--:|:--:|
| ![No DOF](noDOF.png) | ![Focaldist = 5.0](DOF1.png) |
| *Pin-hole camera projection* | *Simulated lens blur with finite aperture* |

When depth of field is enabled, primary rays spawn from a disk sampled on the virtual lens, focus on either the configured focal distance (static float focalLength) or the camera’s look-at point, and then normalize through that target to emulate a finite-aperture camera rather than a pinhole. The same RNG stream driving anti-aliasing powers the concentric disk sample, so each iteration explores a new combination of pixel and lens offsets.

---

### Denoise
| Without OIDN | With OIDN |
|:--:|:--:|
| ![Before OIDN](beforeDnoise.png) | ![After OIDN](gems.png) |
| *Raw noisy output before denoising* | *Cleaned result using Intel Open Image Denoise (OIDN)* |

Besides color(beauty) buffer, I also added normal and albedo buffers.

---

## Reinhardt, ACES and Gamma Correction
| Without Tone Mapping | With Tone Mapping & Gamma |
|:--:|:--:|
| ![Before Correction](WithoutCorrection.png) | ![After Correction](WithCorrection.png) |
| *Raw linear HDR output* | *Tone-mapped and gamma-corrected result using Reinhardt and ACES curves* |

---

## Mesh and Texture Loading
Mesh loading: Scenes reference glTF assets in JSON, and the loader uses TinyGLTF to expand each primitive into indexed triangles with positions, normals, and UVs while also recording which base-color texture, if any, is bound to that primitive. Newly imported triangles are appended to the global mesh list, their per-mesh AABBs tracked for top-level culling, and (when enabled) a per-object BVH is built so CUDA traversal can skip empty space efficiently.

Texture loading: glTF images arrive as CPU-side `CpuTexture` blobs that preserve width, height, and component count, get appended to the renderer’s texture atlas, and are uploaded a single time into CUDA arrays during scene initialization. During intersection the code barycentrically interpolates triangle UVs, fetches the texel if a valid index is present, and caches that color on the path segment so the shading stage can override the material albedo with textured data on the very next bounce.
(Only base map is supported)

---

## Performance Analysis

### Sort by Material

To improve shading coherence, I added a macro in `pathtrace.cu` to toggle whether to **sort path segments by material type** each bounce.

To reduce branch divergence in the shading kernel, the path tracer performs a **material sort** on all active rays before shading:
1. A small kernel first writes the hit material ID for each valid intersection (or `INT_MAX` for misses).
2. Then, a `thrust::sort_by_key` call reorders both the `PathSegment` and `ShadeableIntersection` arrays in lock-step on the device.
3. As a result, adjacent threads in a warp now process the same BSDF type, minimizing divergent branching within the shading kernel.

This sorting step adds a measurable overhead due to the radix sort at every bounce. Therefore, the performance impact depends heavily on scene complexity — scenes with many different materials benefit from reduced divergence, while simple or uniform-material scenes may not see improvement.

| Scene | Sorting Enabled | FPS | Sorting Disabled | FPS | Notes |
|:--|:--:|:--:|:--:|:--:|:--|
| Single Material Scene | Yes | **1.6** | No | **2.2** | Overhead dominates; no divergence to reduce |
| Gem Scene (Multiple Materials) | Yes | **0.10 (10,996.9 ms)** | No | **0.10 (10,854.0 ms)** | Sorting cost offsets divergence reduction |

Although sorting introduces extra work per bounce, its advantage becomes clearer as **material variety increases**.  
When scenes contain many distinct but **similar BSDF types** (e.g., many glossy or refractive materials with small parameter differences), sorting still groups similar shaders together — improving warp coherence and cache utilization.  
As the number of materials grows further, **the relative sorting cost stays roughly constant**, but **the shading divergence without sorting worsens**.  
Eventually, for very complex scenes with numerous material types, **sorting by material becomes faster overall** than leaving the paths unsorted.

### Stream Compaction

After every bounce, I mark rays that are still alive, run an exclusive scan to compute their scatter destinations, and scatter the survivors into a temporary buffer while packing the terminated paths at the end. Swapping the buffers shrinks `num_paths`, preventing future intersection and shading passes from touching finished rays. The scan/scatter work is pure overhead, but it quickly amortizes because each subsequent bounce launches fewer threads and performs fewer memory accesses. The benefit is most noticeable in deeper scenes where many rays terminate early (e.g., hitting lights or escaping the scene).

### BVH
![Diamond](diamond.png)
To implement this feature: meshes are preprocessed on the CPU into a binary BVH by recursively splitting triangle index ranges along the largest centroid axis until a small leaf size is reached. The device intersection routine then traverses this BVH using an explicit stack before testing individual triangles, falling back to brute force if a mesh lacks BVH data.

Skipping entire bounding boxes greatly reduces the number of triangle intersection tests for detailed models, so mesh-heavy scenes see large speedups. The traversal introduces extra per-ray logic and stack memory, meaning small meshes or those already culled by top-level bounds may experience a slight overhead compared to direct iteration.

A compile-time macro `USE_BVH` is provided in sceneStruct.h to toggle BVH.  
With BVH enabled, the diamond scene renders at **~0.8 FPS**, compared to **~0.4 FPS** without it — roughly a **2× performance improvement**, primarily due to fewer per-ray triangle intersection tests and better memory coherence during traversal.

### RR
Russian roulette termination kicks in after the third bounce: I compute a luminance-based continuation probability, randomly terminate dim paths, and renormalize the surviving ray energy to keep the estimator unbiased. This reduces the average path length so later iterations trace fewer rays, especially in dark or highly absorptive materials. The trade-off is increased variance when a path is terminated early, so convergence can be noisier despite the raw performance gain; bright, low-absorption scenes benefit less because most paths survive the roulette step.

## Bugs

![Bug1](Pistol.png)
I assumed that CUDA and GLB used opposite conventions for the **Y component of UV coordinates** when sampling textures.  So texture was off.

![Bug2](DiffuseTooLight.png)
Additionally, I discovered that I wasn’t properly decrementing remainingBounces **at the start of** scatterRay.  
This caused each path to perform **one extra bounce**, leading to **brighter-than-expected renders** due to excess light accumulation.

## Other
I edited CMakeLists.txt to include Intel Open Image Denoise.
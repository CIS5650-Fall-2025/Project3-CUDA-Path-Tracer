CUDA Path Tracer
================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 3**

* Sirui Zhu
  * [LinkedIn](https://www.linkedin.com/in/sirui-zhu-28a24a260/)
* Tested on: Windows 11, i7-13620H, RTX 4060 (Personal)

## Showcase

| ![Bastion](Bastion.png) | ![Gems](gems.png) |
|:--:|:--:|
| *Bastion Scene* | *Gems Scene* |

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

---

### Reflection
| Perfect Specular | Glossy Reflection |
|:--:|:--:|
| ![Specular](Specular.png) | ![Glossy](Glossy.png) |
| *Ideal mirror reflection* | *Reflection with roughness* |

---

### Refraction
| IOR = 1.5 | IOR = 2.417 (Total Internal Reflection) |
|:--:|:--:|
| ![IOR = 1.5](Refractive.png) | ![IOR = 2.417 Total Internal Reflection](TIR.png) |
| *Dielectric* | *Total Internal Reflection at high IOR* |

---

### Depth of Field
| No DOF | Focal Distance = 5.0 |
|:--:|:--:|
| ![No DOF](noDOF.png) | ![Focaldist = 5.0](DOF1.png) |
| *Pin-hole camera projection* | *Simulated lens blur with finite aperture* |

## Performance Analysis

### Sort by Material

### Stream Compaction

### BVH

### RR

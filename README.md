CUDA Path Tracer
================

**University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 3**

* Yuning Wen
* Tested on: Windows 11, i9-12900H @ 2.50GHz 16GB, NVIDIA GeForce RTX 3060 Laptop GPU (Personal Laptop)

### README

![final result](./img/Result%20Records/Finalize.png)

Within this project, I have tried some basic implementations to improve the visual result of path tracing. In the near future, I'll also try to make various kind of improvements and gradually implement within this project.

#### Introduction

After implemented the shading kernel with BSDF evaluations, stream compacted path termination, sorting by material, and stochastic sampled antialiasing, I have reached the very start of a cornell box.

![cornell](./img/Result%20Records/Cornell-diffuse%20only-500%20Samples.png) **(500 spp)**

#### Multiple Importance Sampling

By using Next Event Estimator and combine with BSDF through Multiple Importance Sampling, the path tracer may get light and generate color easier. This makes the final result brighter.

| Original (500 spp) | With MIS (500 spp) |
|-|-|
|![original](./img/Result%20Records/Cornell-diffuse%20only-500%20Samples.png)|![mis](./img/Result%20Records/Cornell-MIS-500%20Samples.png)|

It may be a little bit hard to see, but the picture ont the right is slightly brighter than the one on the left.

#### Reflection and Refraction

Reflection and Refraction are two important concept in the real world when talking about light and rays. Implementing these two concepts may simulate more real materials.

| Reflection (500 spp) | Refraction (500 spp) |
|-|-|
|![reflection](./img/Result%20Records/Cornell-MIS%20with%20Specular%20with%20RR-500%20Samples.png)|![refraction](./img/Result%20Records/Cornell-MIS%20with%20Refraction%20with%20RR-500%20Samples.png)|

For reflection, it looks pretty like a glass ball or a iron ball that is highly reflective; for refraction, since the path will take the color of the material when refract within the material, the whole sphere thus looks like a white sphere that may hardly refract light.

#### Better random number sequences

By using stratified random sampling, the light may now not really diffuse to the surroundings and more restricted and regular

| Pure Random (500 spp) | Stratified Random Sampling (500 spp) |
|-|-|
|![random](./img/Result%20Records/Focus%20on%20light-Random-500%20Samples.png)|![stratified](./img/Result%20Records/Focus%20on%20light-Stratified-500%20Samples.png)|

It may be hard to see the difference, but the light on the right is more concentrated and seems to be more regular at least to me, and thus I believe that it forms better details.

What's more, I have also implemented halton when I'm trying to sample in a different way on my simulation of lens. However, the result seems to be not so good, and thus I'm not using it in my final result. Here is a sample of using halton.

![halton](./img/Result%20Records/try%20halton.png)

#### Physically-based depth-of-field

By implementing physically-based depth-of-field and setting the parameter of a lens' focus and radius, the methods may then generate pictures that looks like it's taken by a camera. Here I'll directly use my final result as contraction.

| Without depth-of-field (2000 spp) | With depth-of-field (2000 spp)|
|-|-|
| ![final no dof](./img/Result%20Records/Final%20no%20DOF.png) | ![final](./img/Result%20Records/Finalize.png) |

It's easy to see that the scene on the left has everything the same clearness, while on the right side the things far away are more blurry and are not as clear as the centered sphere. Even the blue disk on the left of the scene becomes vague as not centered.

#### Russian Roulette (Performance improvement)

For russian roulette, this is not only a performance improvement, but also a simulation of rays consume all its energy before it reaches the camera and being recorded.

| Without Russian Roulette | With Russian Roulette|
|-|-|
|![worr](./img/Result%20Records/halfway%20without%20rr.png)|![wrr](./img/Result%20Records/halfway%20with%20rr.png)|

By looking at the application average, there's about a 10 ms/frame improvement after applying Russian Roulette. It is a small improvement, but it's still a improvement.

#### Simple Summary

For this project, I have only implemented some simple methods and a simple scene to show my implementation. In the near future, I'll gradually implement more features and try to create more interesting scenes within this project.
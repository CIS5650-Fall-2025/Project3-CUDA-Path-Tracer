#include "pathtrace.h"

#include <cstdio>
#include <cuda.h>
#include <cmath>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include <thrust/remove.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <vector>

#include "sceneStructs.h"
#include "scene.h"
#include "glm/glm.hpp"
#include "glm/gtx/norm.hpp"
#include "utilities.h"
#include "intersections.h"
#include "interactions.h"

#include <oidn/include/OpenImageDenoise/oidn.hpp>

#define ERRORCHECK 1

#define SIGMA 0.8f //for gaussian

#define SORTBYMATERIAL 1

#define DOF 1


#define FILENAME (strrchr(__FILE__, '/') ? strrchr(__FILE__, '/') + 1 : __FILE__)
#define checkCUDAError(msg) checkCUDAErrorFn(msg, FILENAME, __LINE__)
void checkCUDAErrorFn(const char* msg, const char* file, int line)
{
#if ERRORCHECK
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (cudaSuccess == err)
    {
        return;
    }

    fprintf(stderr, "CUDA error");
    if (file)
    {
        fprintf(stderr, " (%s:%d)", file, line);
    }
    fprintf(stderr, ": %s: %s\n", msg, cudaGetErrorString(err));
#ifdef _WIN32
    getchar();
#endif // _WIN32
    exit(EXIT_FAILURE);
#endif // ERRORCHECK
}

__host__ __device__
thrust::default_random_engine makeSeededRandomEngine(int iter, int index, int depth)
{
    int h = utilhash((1 << 31) | (depth << 22) | iter) ^ utilhash(index);
    return thrust::default_random_engine(h);
}

//Kernel that writes the image to the OpenGL PBO directly.
__global__ void sendImageToPBO(uchar4* pbo, glm::ivec2 resolution, int iter, glm::vec3* image)
{
    int x = (blockIdx.x * blockDim.x) + threadIdx.x;
    int y = (blockIdx.y * blockDim.y) + threadIdx.y;

    if (x < resolution.x && y < resolution.y)
    {
        int index = x + (y * resolution.x);
        glm::vec3 pix = image[index];

        glm::ivec3 color;
        color.x = glm::clamp((int)(pix.x / iter * 255.0), 0, 255);
        color.y = glm::clamp((int)(pix.y / iter * 255.0), 0, 255);
        color.z = glm::clamp((int)(pix.z / iter * 255.0), 0, 255);

        // Each thread writes one pixel location in the texture (textel)
        pbo[index].w = 0;
        pbo[index].x = color.x;
        pbo[index].y = color.y;
        pbo[index].z = color.z;
    }
}

static Scene* hst_scene = NULL;
static GuiDataContainer* guiData = NULL;
static glm::vec3* dev_image = NULL;
static Geom* dev_geoms = NULL;
static Material* dev_materials = NULL;
static PathSegment* dev_paths = NULL;
static ShadeableIntersection* dev_intersections = NULL;
// TODO: static variables for device memory, any extra info you need, etc
// ...
static int* dev_bools = NULL;
static int* dev_indices = NULL;
static PathSegment* dev_paths_temp = NULL;
static int* dev_materialIDs = NULL;
static Triangle* dev_meshTriangles = NULL;
static BvhNode* dev_bvhNodes = NULL;
static int* dev_bvhTriIndices = NULL;
static float lenseRadius = 0.1f;
static float focalLength = 8.0f;

//denoise 
static oidn::DeviceRef device;
static oidn::BufferRef colorBuf;
static oidn::BufferRef normalBuf;
static oidn::BufferRef albedoBuf;
static oidn::FilterRef filter;
static oidn::FilterRef normalFilter;
static oidn::FilterRef albedoFilter;
static glm::vec3* dev_normals;
static glm::vec3* dev_albedo;
static glm::vec3* dev_denoised_image = NULL;
static glm::vec3* dev_textures = NULL;
static std::vector<glm::vec3> host_textures;



void InitDataContainer(GuiDataContainer* imGuiData)
{
    guiData = imGuiData;
}

void pathtraceInit(Scene* scene)
{
    hst_scene = scene;

    const Camera& cam = hst_scene->state.camera;
    const int pixelcount = cam.resolution.x * cam.resolution.y;

    cudaMalloc(&dev_image, pixelcount * sizeof(glm::vec3));
    cudaMemset(dev_image, 0, pixelcount * sizeof(glm::vec3));

    cudaMalloc(&dev_paths, pixelcount * sizeof(PathSegment));

    cudaMalloc(&dev_geoms, scene->geoms.size() * sizeof(Geom));
    cudaMemcpy(dev_geoms, scene->geoms.data(), scene->geoms.size() * sizeof(Geom), cudaMemcpyHostToDevice);

    cudaMalloc(&dev_materials, scene->materials.size() * sizeof(Material));
    //cudaMemcpy(dev_materials, scene->materials.data(), scene->materials.size() * sizeof(Material), cudaMemcpyHostToDevice);

    if (dev_textures != NULL)
    {
        cudaFree(dev_textures);
        dev_textures = NULL;
    }
    host_textures.clear();

    std::vector<Material> hostMaterials = scene->materials;
    const auto& sceneTextures = scene->getTextures();
    std::vector<int> textureOffsets(sceneTextures.size(), 0);

    for (size_t texIdx = 0; texIdx < sceneTextures.size(); ++texIdx)
    {
        const LoadedTexture& tex = sceneTextures[texIdx];
        textureOffsets[texIdx] = static_cast<int>(host_textures.size());

        for (int y = 0; y < tex.height; ++y)
        {
            for (int x = 0; x < tex.width; ++x)
            {
                int baseIndex = (y * tex.width + x) * tex.comp;
                float r = tex.comp >= 1 ? tex.data[baseIndex] / 255.f : 0.f;
                float g = tex.comp >= 2 ? tex.data[baseIndex + 1] / 255.f : r;
                float b = tex.comp >= 3 ? tex.data[baseIndex + 2] / 255.f : r;
                host_textures.emplace_back(r, g, b);
            }
        }
    }

    for (auto& material : hostMaterials)
    {
        if (material.textureIndex >= 0)
        {
            if (material.textureIndex < static_cast<int>(textureOffsets.size()))
            {
                material.textureIndex = textureOffsets[material.textureIndex];
            }
            else
            {
                material.textureIndex = -1;
                material.textureWidth = 0;
                material.textureHeight = 0;
            }
        }
    }

    if (!host_textures.empty())
    {
        cudaMalloc(&dev_textures, sizeof(glm::vec3) * host_textures.size());
        cudaMemcpy(dev_textures, host_textures.data(),
            sizeof(glm::vec3) * host_textures.size(), cudaMemcpyHostToDevice);
    }

    if (!hostMaterials.empty())
    {
        cudaMemcpy(dev_materials, hostMaterials.data(), hostMaterials.size() * sizeof(Material), cudaMemcpyHostToDevice);
    }

    cudaMalloc(&dev_intersections, pixelcount * sizeof(ShadeableIntersection));
    cudaMemset(dev_intersections, 0, pixelcount * sizeof(ShadeableIntersection));

    // TODO: initialize any extra device memeory you need
    cudaMalloc(&dev_bools, pixelcount * sizeof(int));

    cudaMalloc(&dev_indices, pixelcount * sizeof(int));

    cudaMalloc(&dev_paths_temp, pixelcount * sizeof(PathSegment));

    cudaMalloc(&dev_materialIDs, pixelcount * sizeof(int));

    if (!scene->meshTriangles.empty()) {
        cudaMalloc(&dev_meshTriangles, scene->meshTriangles.size() * sizeof(Triangle));
        cudaMemcpy(dev_meshTriangles, scene->meshTriangles.data(), scene->meshTriangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice);
    }

    //denoise 

    cudaMalloc(&dev_normals, pixelcount * sizeof(glm::vec3));
    cudaMemset(dev_normals, 0, pixelcount * sizeof(glm::vec3));

    cudaMalloc(&dev_albedo, pixelcount * sizeof(glm::vec3));
    cudaMemset(dev_albedo, 0, pixelcount * sizeof(glm::vec3));

    cudaMalloc(&dev_denoised_image, pixelcount * sizeof(glm::vec3));
    cudaMemset(dev_denoised_image, 0, pixelcount * sizeof(glm::vec3));
    
    device = oidn::newDevice(oidn::DeviceType::CUDA);
    device.commit();

    colorBuf = device.newBuffer(pixelcount * sizeof(glm::vec3));
    normalBuf = device.newBuffer(pixelcount * sizeof(glm::vec3));
    albedoBuf = device.newBuffer(pixelcount * sizeof(glm::vec3));

    filter = device.newFilter("RT");

    albedoFilter = device.newFilter("RT");
    albedoFilter.setImage("albedo", albedoBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    albedoFilter.setImage("output", albedoBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    albedoFilter.commit();

    normalFilter = device.newFilter("RT");
    normalFilter.setImage("normal", normalBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    normalFilter.setImage("output", normalBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    normalFilter.commit();

    filter.setImage("color", colorBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    filter.setImage("normal", normalBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    filter.setImage("albedo", albedoBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    filter.setImage("output", colorBuf, oidn::Format::Float3, cam.resolution.x, cam.resolution.y);
    filter.set("hdr", true);
    filter.set("cleanAux", true);
    filter.commit();


#if USE_BVH
    if (!scene->bvhNodes.empty()) {
        cudaMalloc(&dev_bvhNodes, scene->bvhNodes.size() * sizeof(BvhNode));
        cudaMemcpy(dev_bvhNodes, scene->bvhNodes.data(), scene->bvhNodes.size() * sizeof(BvhNode), cudaMemcpyHostToDevice);
    }

    if (!scene->bvhTriIndices.empty()) {
        cudaMalloc(&dev_bvhTriIndices, scene->bvhTriIndices.size() * sizeof(int));
        cudaMemcpy(dev_bvhTriIndices, scene->bvhTriIndices.data(), scene->bvhTriIndices.size() * sizeof(int), cudaMemcpyHostToDevice);
    }
#endif

    checkCUDAError("pathtraceInit");
}

void pathtraceFree()
{
    cudaFree(dev_image);  // no-op if dev_image is null
    cudaFree(dev_paths);
    cudaFree(dev_geoms);
    cudaFree(dev_materials);
    cudaFree(dev_intersections);
    // TODO: clean up any extra device memory you created
    cudaFree(dev_bools);
    cudaFree(dev_indices);
    cudaFree(dev_paths_temp);
    cudaFree(dev_materialIDs);
    cudaFree(dev_meshTriangles);
    cudaFree(dev_normals);
    cudaFree(dev_albedo);
    cudaFree(dev_denoised_image);
    cudaFree(dev_textures);
    dev_textures = NULL;
    host_textures.clear();
#if USE_BVH
    cudaFree(dev_bvhNodes);
    cudaFree(dev_bvhTriIndices);
#endif
    colorBuf.release();
    normalBuf.release();
    albedoBuf.release();
    normalFilter.release();
    albedoFilter.release();
    filter.release();
    device.release();

    checkCUDAError("pathtraceFree");
}

//for anti-aliasing 
__host__ __device__ inline float gaussianWeight(float x, float y)
{
    float x2 = x * x + y * y;
    float sigma2 = SIGMA * SIGMA;
    return expf(-x2 / (2.f * sigma2));
}

/**
* Generate PathSegments with rays from the camera through the screen into the
* scene, which is the first bounce of rays.
*
* Antialiasing - add rays for sub-pixel sampling
* motion blur - jitter rays "in time"
* lens effect - jitter ray origin positions based on a lens
*/
__global__ void generateRayFromCamera(Camera cam, int iter, int traceDepth, PathSegment* pathSegments, float lenseRadius, float focalLength)
{
    int x = (blockIdx.x * blockDim.x) + threadIdx.x;
    int y = (blockIdx.y * blockDim.y) + threadIdx.y;

    if (x < cam.resolution.x && y < cam.resolution.y) {
        int index = x + (y * cam.resolution.x);
        PathSegment& segment = pathSegments[index];

        segment.ray.origin = cam.position;
        segment.color = glm::vec3(1.0f, 1.0f, 1.0f);

        // TODO: implement antialiasing by jittering the ray
        thrust::default_random_engine rng = makeSeededRandomEngine(iter, index, 0);
        thrust::uniform_real_distribution<float> u01(0.f, 1.f);

        float xOffset = u01(rng) - 0.5f;
        float yOffset = u01(rng) - 0.5f;
        float weight = gaussianWeight(xOffset, yOffset);

        float newX = x + 0.5f + xOffset;
        float newY = y + 0.5f + yOffset;

        glm::vec3 pinholeDir = glm::normalize(cam.view - cam.right * cam.pixelLength.x * ((float)newX - (float)cam.resolution.x * 0.5f) - cam.up * cam.pixelLength.y * ((float)newY - (float)cam.resolution.y * 0.5f));
        glm::vec3 rayOrigin = cam.position;

        segment.ray.direction = pinholeDir;
        segment.ray.origin = rayOrigin;

#if DOF  
        cam.focalLength = focalLength;

        float focalDist = (cam.focalLength > 0.0f) ? cam.focalLength : glm::length(cam.lookAt - cam.position);
        float t = focalDist / glm::dot(cam.view, pinholeDir);
        glm::vec3 focusPoint = rayOrigin + pinholeDir * t;

        float r = sqrtf(u01(rng));
        float theta = 2.f * PI * u01(rng);
        float dx = r * cosf(theta);
        float dy = r * sinf(theta);

        glm::vec3 lensOffset = cam.right * (dx * lenseRadius) + cam.up * (dy * lenseRadius);
        segment.ray.origin = rayOrigin + lensOffset;
        segment.ray.direction = glm::normalize(focusPoint - segment.ray.origin);
#endif

        segment.pixelIndex = index;
        segment.remainingBounces = traceDepth;
        segment.totalDepth = traceDepth;
        segment.weight = weight;
        segment.firstHit = false;
    }
}

// TODO:
// computeIntersections handles generating ray intersections ONLY.
// Generating new rays is handled in your shader(s).
// Feel free to modify the code below.
__global__ void computeIntersections(
    int depth,
    int num_paths,
    PathSegment* pathSegments,
    Geom* geoms,
    int geoms_size,
    ShadeableIntersection* intersections,
    Triangle* dev_triangles,
    BvhNode* bvhNodes,
    int* bvhTriIndices)
{
    int path_index = blockIdx.x * blockDim.x + threadIdx.x;

#if !USE_BVH
    (void)bvhNodes;
    (void)bvhTriIndices;
#endif


    if (path_index < num_paths)
    {
        PathSegment pathSegment = pathSegments[path_index];

        float t;
        glm::vec3 intersect_point;
        glm::vec3 normal;
        float t_min = FLT_MAX;
        int hit_geom_index = -1;
        bool outside = true;

        glm::vec3 tmp_intersect;
        glm::vec3 tmp_normal;
        glm::vec2 tmp_uv(0.0f);
        int tmp_materialId = -1;
        glm::vec2 best_uv(0.0f);
        int best_materialId = -1;

        // naive parse through global geoms

        for (int i = 0; i < geoms_size; i++)
        {
            Geom& geom = geoms[i];

            if (geom.type == CUBE)
            {
                t = boxIntersectionTest(geom, pathSegment.ray, tmp_intersect, tmp_normal, outside);
            }
            else if (geom.type == SPHERE)
            {
                t = sphereIntersectionTest(geom, pathSegment.ray, tmp_intersect, tmp_normal, outside);
            }
            // TODO: add more intersection tests here... triangle? metaball? CSG?
            else {
                t = meshIntersectionTest(geom, pathSegment.ray, tmp_intersect, tmp_normal, outside, dev_triangles, bvhNodes, bvhTriIndices, tmp_uv, tmp_materialId);
            }

            // Compute the minimum t from the intersection tests to determine what
            // scene geometry object was hit first.
            if (t > 0.0f && t_min > t)
            {
                t_min = t;
                hit_geom_index = i;
                intersect_point = tmp_intersect;
                normal = tmp_normal;
                best_materialId = geoms[i].materialid;
                best_uv = glm::vec2(0.0f);
                if (geom.type == MESH) {
                    best_uv = tmp_uv;
                    if (tmp_materialId >= 0) {
                        best_materialId = tmp_materialId;
                    }
                }
            }
        }

        if (hit_geom_index == -1)
        {
            intersections[path_index].t = -1.0f;
            intersections[path_index].uv = glm::vec2(0.0f);
        }
        else
        {
            // The ray hits something
            intersections[path_index].t = t_min;
            intersections[path_index].materialId = best_materialId;
            intersections[path_index].surfaceNormal = normal;
            intersections[path_index].intersectPoint = intersect_point;
            intersections[path_index].uv = best_uv;
        }
    }
}

// LOOK: "fake" shader demonstrating what you might do with the info in
// a ShadeableIntersection, as well as how to use thrust's random number
// generator. Observe that since the thrust random number generator basically
// adds "noise" to the iteration, the image should start off noisy and get
// cleaner as more iterations are computed.
//
// Note that this shader does NOT do a BSDF evaluation!
// Your shaders should handle that - this can allow techniques such as
// bump mapping.
__global__ void shadeMaterial(
    int iter,
    int num_paths,
    ShadeableIntersection* shadeableIntersections,
    PathSegment* pathSegments,
    Material* materials,
    glm::vec3* dev_textures,
    glm::vec3* dev_normals,
    glm::vec3* dev_albedo,
    int depth)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (pathSegments[idx].remainingBounces <= 0)
    {
        return;
    }

    if (idx < num_paths)
    {
        ShadeableIntersection intersection = shadeableIntersections[idx];
        if (intersection.t > 0.0f) // if the intersection exists...
        {
          // Set up the RNG
          // LOOK: this is how you use thrust's RNG! Please look at
          // makeSeededRandomEngine as well.
            thrust::default_random_engine rng = makeSeededRandomEngine(iter, idx, pathSegments[idx].remainingBounces);
            thrust::uniform_real_distribution<float> u01(0, 1);

            Material material = materials[intersection.materialId];
            glm::vec3 materialColor = material.color;

            if (material.textureIndex >= 0 && material.textureWidth > 0 && material.textureHeight > 0 && dev_textures != nullptr)
            {
                float u = intersection.uv.x;
                float v = intersection.uv.y;
                u = u - floorf(u);
                v = v - floorf(v);
                if (u < 0.0f) u += 1.0f;
                if (v < 0.0f) v += 1.0f;

                int texWidth = material.textureWidth;
                int texHeight = material.textureHeight;
                if (texWidth > 0 && texHeight > 0)
                {
                    int x = glm::clamp(static_cast<int>(u * (texWidth - 1)), 0, texWidth - 1);
                    int y = glm::clamp(static_cast<int>((1.0f - v) * (texHeight - 1)), 0, texHeight - 1);
                    int texelIndex = material.textureIndex + y * texWidth + x;
                    glm::vec3 texelColor = dev_textures[texelIndex];
                    materialColor *= texelColor;
                }
            }

            // If the material indicates that the object was a light, "light" the ray
            if (material.emittance > 0.0f) {
                pathSegments[idx].color *= (materialColor * material.emittance);
                if (depth == 1) {
                    dev_normals[pathSegments[idx].pixelIndex] += glm::vec3(0.f);
                    dev_albedo[pathSegments[idx].pixelIndex] += materialColor * material.emittance;
                }
                pathSegments[idx].remainingBounces = 0;
            }
            // Otherwise, do some pseudo-lighting computation. This is actually more
            // like what you would expect from shading in a rasterizer like OpenGL.
            // TODO: replace this! you should be able to start with basically a one-liner
            else {
                material.color = materialColor;
                scatterRay(pathSegments[idx], intersection.intersectPoint,intersection.surfaceNormal,material, rng, dev_normals, dev_albedo, idx, depth);
            }
            // If there was no intersection, color the ray black.
            // Lots of renderers use 4 channel color, RGBA, where A = alpha, often
            // used for opacity, in which case they can indicate "no opacity".
            // This can be useful for post-processing and image compositing.
        }
        else {
            pathSegments[idx].color = glm::vec3(0.0f);
            pathSegments[idx].remainingBounces = 0;
        }
    }
}

__global__ void kernIdentifyAlive(
    int num_paths,
    int* bools,
    PathSegment* paths)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_paths) {
        bools[idx] = (paths[idx].remainingBounces > 0) ? 1 : 0;
    }
}

__global__ void kernSortByMaterial(
    int num_paths,
    const ShadeableIntersection* intersections,
    int* materialIDs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_paths)
    {
        const ShadeableIntersection& intersection = intersections[idx];
        materialIDs[idx] = (intersection.t > 0.f) ? intersection.materialId : INT_MAX;
    }
}

__global__ void kernScatter(
    int num_paths,
    PathSegment* odata,
    PathSegment* idata,
    int* bools,
    int* indices,
    int aliveCount)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_paths)
    {
        int outIdx;
        if (bools[idx] == 1)
        {
            outIdx = indices[idx];
        }
        else
        {
            outIdx = aliveCount + (idx - indices[idx]);
        }

        odata[outIdx] = idata[idx];
    }
    
}

void scan(int n, int* odata, const int* idata) {
    if (n <= 0) return;
    thrust::device_vector<int> d_in(idata, idata + n);
    thrust::device_vector<int> d_out(n);

    thrust::exclusive_scan(d_in.begin(), d_in.end(), d_out.begin());

    thrust::copy(d_out.begin(), d_out.end(), odata);
}

//denoise

__global__ void PrepareDenoiseInputs(int nPaths, const glm::vec3* image, const glm::vec3* albedo, const glm::vec3* normals,
    glm::vec3* colorOut, glm::vec3* normalOut, glm::vec3* albedoOut)
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (index < nPaths)
    {
        glm::vec3 n = normals[index];
        float lenSq = glm::dot(n, n);
        normalOut[index] = lenSq > 0.0f ? n / sqrtf(lenSq) : glm::vec3(0.0f);
        albedoOut[index] = albedo[index];
        colorOut[index] = image[index];
    }
}


__global__ void ApplyDenoiseResults(int nPaths, glm::vec3* image, glm::vec3* colorIn)
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;

    if (index < nPaths)
    {

        image[index] = colorIn[index];

    }
}


// Add the current iteration's output to the overall image
__global__ void finalGather(int nPaths, glm::vec3* image, PathSegment* iterationPaths)
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;

    if (index < nPaths)
    {
        PathSegment iterationPath = iterationPaths[index];
        image[iterationPath.pixelIndex] += iterationPath.color * iterationPath.weight;
    }
}

/**
 * Wrapper for the __global__ call that sets up the kernel calls and does a ton
 * of memory management
 */
void pathtrace(uchar4* pbo, int frame, int iter)
{
    const int traceDepth = hst_scene->state.traceDepth;
    const Camera& cam = hst_scene->state.camera;
    const int pixelcount = cam.resolution.x * cam.resolution.y;

    // 2D block for generating ray from camera
    const dim3 blockSize2d(8, 8);
    const dim3 blocksPerGrid2d(
        (cam.resolution.x + blockSize2d.x - 1) / blockSize2d.x,
        (cam.resolution.y + blockSize2d.y - 1) / blockSize2d.y);

    // 1D block for path tracing
    const int blockSize1d = 128;

    ///////////////////////////////////////////////////////////////////////////

    // Recap:
    // * Initialize array of path rays (using rays that come out of the camera)
    //   * You can pass the Camera object to that kernel.
    //   * Each path ray must carry at minimum a (ray, color) pair,
    //   * where color starts as the multiplicative identity, white = (1, 1, 1).
    //   * This has already been done for you.
    // * For each depth:
    //   * Compute an intersection in the scene for each path ray.
    //     A very naive version of this has been implemented for you, but feel
    //     free to add more primitives and/or a better algorithm.
    //     Currently, intersection distance is recorded as a parametric distance,
    //     t, or a "distance along the ray." t = -1.0 indicates no intersection.
    //     * Color is attenuated (multiplied) by reflections off of any object
    //   * TODO: Stream compact away all of the terminated paths.
    //     You may use either your implementation or `thrust::remove_if` or its
    //     cousins.
    //     * Note that you can't really use a 2D kernel launch any more - switch
    //       to 1D.
    //   * TODO: Shade the rays that intersected something or didn't bottom out.
    //     That is, color the ray by performing a color computation according
    //     to the shader, then generate a new ray to continue the ray path.
    //     We recommend just updating the ray's PathSegment in place.
    //     Note that this step may come before or after stream compaction,
    //     since some shaders you write may also cause a path to terminate.
    // * Finally, add this iteration's results to the image. This has been done
    //   for you.

    // TODO: perform one iteration of path tracing

    generateRayFromCamera << <blocksPerGrid2d, blockSize2d >> > (cam, iter, traceDepth, dev_paths, lenseRadius, focalLength);
    checkCUDAError("generate camera ray");

    int depth = 0;
    PathSegment* dev_path_end = dev_paths + pixelcount;
    int num_paths = dev_path_end - dev_paths;

    // --- PathSegment Tracing Stage ---
    // Shoot ray into scene, bounce between objects, push shading chunks

    bool iterationComplete = false;
    while (!iterationComplete)
    {
        // clean shading chunks
        cudaMemset(dev_intersections, 0, pixelcount * sizeof(ShadeableIntersection));

        // tracing
        dim3 numblocksPathSegmentTracing = (num_paths + blockSize1d - 1) / blockSize1d;

#if USE_BVH
        BvhNode* activeBvhNodes = dev_bvhNodes;
        int* activeBvhTriIndices = dev_bvhTriIndices;
#else
        BvhNode* activeBvhNodes = nullptr;
        int* activeBvhTriIndices = nullptr;
#endif

        computeIntersections<<<numblocksPathSegmentTracing, blockSize1d>>> (
            depth,
            num_paths,
            dev_paths,
            dev_geoms,
            hst_scene->geoms.size(),
            dev_intersections,
            dev_meshTriangles,
            dev_bvhNodes,
            dev_bvhTriIndices
        );
        checkCUDAError("trace one bounce");
        cudaDeviceSynchronize();

        depth++;

        // TODO:
        // --- Shading Stage ---
        // Shade path segments based on intersections and generate new rays by
        // evaluating the BSDF.
        // Start off with just a big kernel that handles all the different
        // materials you have in the scenefile.
        // TODO: compare between directly shading the path segments and shading
        // path segments that have been reshuffled to be contiguous in memory.

        //sort by material
#if SORTBYMATERIAL
        dim3 numblocksMaterial = (num_paths + blockSize1d - 1) / blockSize1d;
        kernSortByMaterial << <numblocksMaterial, blockSize1d >> > (
            num_paths,
            dev_intersections,
            dev_materialIDs);
        checkCUDAError("sort materials by ID");
        auto keysBegin = thrust::device_pointer_cast(dev_materialIDs);
        auto combineBegin = thrust::make_zip_iterator(thrust::make_tuple(thrust::device_pointer_cast(dev_paths), thrust::device_pointer_cast(dev_intersections)));
        thrust::sort_by_key(thrust::device, keysBegin, keysBegin + num_paths, combineBegin);
        cudaDeviceSynchronize();
#endif

        shadeMaterial<<<numblocksPathSegmentTracing, blockSize1d>>>(
            iter,
            num_paths,
            dev_intersections,
            dev_paths,
            dev_materials,
            dev_textures,
            dev_normals,
            dev_albedo,
            depth
        );

        
        // TODO: should be based off stream compaction results.
       
        cudaDeviceSynchronize();
        checkCUDAError("shade materials");

       if (depth < traceDepth){
            int activePaths = num_paths;
            if (activePaths > 0)
            {
                dim3 numblocksCompaction = (activePaths + blockSize1d - 1) / blockSize1d;

                kernIdentifyAlive << <numblocksCompaction, blockSize1d >> > (activePaths, dev_bools, dev_paths);
                cudaDeviceSynchronize();
                checkCUDAError("identify alive paths");

                scan(activePaths, dev_indices, dev_bools);
                cudaDeviceSynchronize();

                int count = 0;
                int lastBool = 0;
                cudaMemcpy(&count, dev_indices + (activePaths - 1), sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(&lastBool, dev_bools + (activePaths - 1), sizeof(int), cudaMemcpyDeviceToHost);
                int aliveCount = count + lastBool;

                kernScatter << <numblocksCompaction, blockSize1d >> > (
                    activePaths,
                    dev_paths_temp,
                    dev_paths,
                    dev_bools,
                    dev_indices,
                    aliveCount
                    );
                cudaDeviceSynchronize();
                checkCUDAError("kernScatter");

                int tailCount = pixelcount - activePaths;
                if (tailCount > 0)
                {
                    cudaMemcpy(
                        dev_paths_temp + activePaths,
                        dev_paths + activePaths,
                        tailCount * sizeof(PathSegment),
                        cudaMemcpyDeviceToDevice
                    );
                    checkCUDAError("copy finished tail to dev_paths_temp");
                }

                std::swap(dev_paths, dev_paths_temp);

                num_paths = aliveCount;
            }

            if (num_paths <= 0)
            {
                iterationComplete = true;
            }
        }
        else
        {
            iterationComplete = true;
        }

        if (guiData != NULL)
        {
            guiData->TracedDepth = depth;
        }
    }

    // Assemble this iteration and apply it to the image
    dim3 numBlocksPixels = (pixelcount + blockSize1d - 1) / blockSize1d;
    finalGather<<<numBlocksPixels, blockSize1d>>>(pixelcount, dev_image, dev_paths);

    //denoise
    glm::vec3* colorPtr = (glm::vec3*)colorBuf.getData();
    glm::vec3* normalPtr = (glm::vec3*)normalBuf.getData();
    glm::vec3* albedoPtr = (glm::vec3*)albedoBuf.getData();

    PrepareDenoiseInputs << <numBlocksPixels, blockSize1d >> > (pixelcount, dev_image, dev_albedo, dev_normals, colorPtr, normalPtr, albedoPtr);

    albedoFilter.execute();
    normalFilter.execute();

    filter.execute();
    const char* errorMessage;
    if (device.getError(errorMessage) != oidn::Error::None)
        std::cout << "Error: " << errorMessage << std::endl;
    ApplyDenoiseResults << <numBlocksPixels, blockSize1d >> > (pixelcount, dev_denoised_image, colorPtr);

   
    ///////////////////////////////////////////////////////////////////////////

    // Send results to OpenGL buffer for rendering
    sendImageToPBO<<<blocksPerGrid2d, blockSize2d>>>(pbo, cam.resolution, iter, dev_denoised_image);

    // Retrieve image from GPU
    cudaMemcpy(hst_scene->state.image.data(), dev_denoised_image,
        pixelcount * sizeof(glm::vec3), cudaMemcpyDeviceToHost);

    checkCUDAError("pathtrace");
} 
